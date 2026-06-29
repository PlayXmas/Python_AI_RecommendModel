import os
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import pymysql
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from implicit.als import AlternatingLeastSquares
from dotenv import load_dotenv


# =========================
# Config
# =========================
load_dotenv()

@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("DB_HOST", "127.0.0.1")
    user: str = os.getenv("DB_USER", "root")
    password: str = os.getenv("DB_PASS", "")
    database: str = os.getenv("DB_NAME", "film_database")

    top_k: int = int(os.getenv("TOP_K", "50"))
    factors: int = int(os.getenv("ALS_FACTORS", "64"))
    iterations: int = int(os.getenv("ALS_ITERATIONS", "20"))
    reg: float = float(os.getenv("ALS_REG", "0.08"))
    alpha: float = float(os.getenv("ALS_ALPHA", "40"))  # confidence scaling

def get_conn(cfg: Settings):
    return pymysql.connect(
        host=cfg.host,
        user=cfg.user,
        password=cfg.password,
        database=cfg.database,
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=True,
        charset="utf8mb4",
    )

# =========================
#  Load interactions
# =========================
def _rating_weight(score_1_to_10: int) -> float:
    """
    Chuyển rating (1..10) thành weight (implicit strength).
    - rating cao => weight cao
    - rating thấp vẫn là interaction nhưng nhẹ (không “phạt”)
    """
    s = max(1, min(10, int(score_1_to_10)))
    # map 1..10 -> 0.2..2.8
    return 0.2 + (s - 1) * (2.6 / 9)

def _watch_weight(progress_sec: int, duration_sec: int | None, runtime_min: int | None, last_watched_at: datetime) -> float:
    """
    Weight cho watch_history (nếu có data).
    - dựa trên tỷ lệ xem (progress/duration)
    - có decay theo recency
    """
    p = max(0, int(progress_sec or 0))
    dur = None
    if duration_sec and int(duration_sec) > 0:
        dur = int(duration_sec)
    elif runtime_min and int(runtime_min) > 0:
        dur = int(runtime_min) * 60

    if not dur or dur <= 0:
        dur = max(p, 1)

    ratio = min(1.0, p / dur)

    now = datetime.now(timezone.utc)
    if last_watched_at.tzinfo is None:
        last_watched_at = last_watched_at.replace(tzinfo=timezone.utc)
    days = max(0.0, (now - last_watched_at).total_seconds() / 86400.0)
    decay = math.exp(-days / 30.0)  # 30 ngày

    # base 0..1.5
    return 1.5 * ratio * decay

def load_interactions(conn) -> list[tuple[int, int, float]]:
    """
    Trả về list (user_id, title_id, weight)
    Dùng đúng bảng của bạn: favorites, ratings, reviews, watch_history
    """
    rows: list[tuple[int, int, float]] = []

    with conn.cursor() as cur:
        # Favorites: mạnh nhất
        cur.execute("""
            SELECT f.user_id, f.title_id
            FROM favorites f
            JOIN titles t ON t.id = f.title_id
            WHERE t.is_public = 1
        """)
        for r in cur.fetchall():
            rows.append((int(r["user_id"]), int(r["title_id"]), 3.0))

        # Ratings: chuyển score -> weight
        cur.execute("""
            SELECT r.user_id, r.title_id, r.score
            FROM ratings r
            JOIN titles t ON t.id = r.title_id
            WHERE t.is_public = 1
        """)
        for r in cur.fetchall():
            rows.append((int(r["user_id"]), int(r["title_id"]), _rating_weight(r["score"])))

        # Reviews: interaction mức vừa
        cur.execute("""
            SELECT rv.user_id, rv.title_id
            FROM reviews rv
            JOIN titles t ON t.id = rv.title_id
            WHERE t.is_public = 1
        """)
        for r in cur.fetchall():
            rows.append((int(r["user_id"]), int(r["title_id"]), 0.8))

        # Watch history: nếu chưa dùng/không có data thì rows thêm rất ít hoặc 0 → vẫn chạy ok
        cur.execute("""
            SELECT wh.user_id, wh.title_id, wh.progress_sec, wh.duration_sec, wh.last_watched_at, t.runtime_min
            FROM watch_history wh
            JOIN titles t ON t.id = wh.title_id
            WHERE t.is_public = 1
        """)
        for r in cur.fetchall():
            w = _watch_weight(
                progress_sec=r["progress_sec"],
                duration_sec=r["duration_sec"],
                runtime_min=r["runtime_min"],
                last_watched_at=r["last_watched_at"],
            )
            if w > 0:
                rows.append((int(r["user_id"]), int(r["title_id"]), float(w)))

    return rows

def aggregate_interactions(raw: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """
    Gộp (user_id, title_id) nếu trùng, cộng weight.
    """
    mp: dict[tuple[int, int], float] = {}
    for u, i, w in raw:
        key = (u, i)
        mp[key] = mp.get(key, 0.0) + float(w)
    return [(u, i, w) for (u, i), w in mp.items() if w > 0]

# =========================
#  Build matrix
# =========================
def build_matrix(interactions: list[tuple[int, int, float]]):
    users = sorted({u for u, _, _ in interactions})
    items = sorted({i for _, i, _ in interactions})

    user2idx = {u: idx for idx, u in enumerate(users)}
    item2idx = {i: idx for idx, i in enumerate(items)}
    idx2user = {idx: u for u, idx in user2idx.items()}
    idx2item = {idx: i for i, idx in item2idx.items()}

    row = np.array([user2idx[u] for u, _, _ in interactions], dtype=np.int32)
    col = np.array([item2idx[i] for _, i, _ in interactions], dtype=np.int32)
    val = np.array([w for _, _, w in interactions], dtype=np.float32)

    mat = coo_matrix((val, (row, col)), shape=(len(users), len(items))).tocsr()
    return mat, idx2user, idx2item

# =========================
# Train + Export
# =========================
def train_als(cfg: Settings, user_item: csr_matrix) -> AlternatingLeastSquares:
    model = AlternatingLeastSquares(
        factors=cfg.factors,
        regularization=cfg.reg,
        iterations=cfg.iterations,
        random_state=42,
    )
    # Implicit ALS dùng confidence matrix: C = 1 + alpha * R
    confidence = (user_item * cfg.alpha).tocsr().astype(np.float32)
    # implicit expects user-items matrix (users x items)
    model.fit(confidence)
    return model

def write_recommendations(conn, cfg: Settings, model: AlternatingLeastSquares, user_item: csr_matrix,
                          idx2user: dict[int, int], idx2item: dict[int, int]):
    # Clear old recs
    with conn.cursor() as cur:
        cur.execute("DELETE FROM user_recommendations")

    batch = []
    BATCH_SIZE = 2000

    # Recommend: trả top_k cho mỗi user, tự loại item đã tương tác
    n_items = user_item.shape[1]
    for uidx in range(user_item.shape[0]):
        user_row = user_item[uidx]
        already = int(user_row.getnnz())
        remaining = n_items - already
        if remaining <= 0:
            continue
        N = min(cfg.top_k, remaining)
        if N <= 0:
            continue
        recs = model.recommend(
            userid=uidx,
            user_items=user_row,
            N=N,
            filter_already_liked_items=True,
        )
        user_id = idx2user[uidx]
        if isinstance(recs, tuple) and len(recs) == 2:
            item_ids, scores = recs
            for item_idx, score in zip(item_ids, scores):
                title_id = idx2item[int(item_idx)]
                batch.append((user_id, title_id, float(score)))
        else:
            for item_idx, score in recs:
                title_id = idx2item[int(item_idx)]
                batch.append((user_id, title_id, float(score)))

        if len(batch) >= BATCH_SIZE:
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO user_recommendations(user_id, title_id, score) VALUES (%s, %s, %s)",
                    batch,
                )
            batch.clear()

    if batch:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO user_recommendations(user_id, title_id, score) VALUES (%s, %s, %s)",
                batch,
            )

def main():
    cfg = Settings()
    print("Config:", cfg)

    conn = get_conn(cfg)
    t0 = time.time()

    raw = load_interactions(conn)
    inter = aggregate_interactions(raw)

    if not inter:
        print("Không có tương tác (favorites/ratings/reviews/watch_history). Không thể train.")
        return

    user_item, idx2user, idx2item = build_matrix(inter)
    print(f"Interactions: {len(inter)} | Users: {user_item.shape[0]} | Items: {user_item.shape[1]}")

    model = train_als(cfg, user_item)
    write_recommendations(conn, cfg, model, user_item, idx2user, idx2item)

    print(f"Done. Wrote user_recommendations. Time: {time.time()-t0:.2f}s")
    conn.close()

if __name__ == "__main__":
    main()
