"""
Hybrid ALS v2 for the film recommendation system.

What this script does:
1. Reads implicit feedback from favorites, ratings, reviews, playback_events, and search clicks.
2. Aggregates those events into one user-title interaction matrix.
3. Trains ALS for collaborative filtering.
4. Re-ranks ALS candidates with lightweight content/search/popularity boosts.
5. Writes final results into user_recommendations for the existing Node.js API.

Run:
    python ml_train_hybrid_als.py

Required packages:
    pip install pymysql python-dotenv numpy scipy implicit
"""

from __future__ import annotations

import math
import os
import re
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import DefaultDict, Iterable, NamedTuple

import numpy as np
import pymysql
from dotenv import load_dotenv
from implicit.als import AlternatingLeastSquares
from scipy.sparse import coo_matrix, csr_matrix


# =============================================================================
# Configuration
# =============================================================================

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # Database
    host: str = os.getenv("DB_HOST", "127.0.0.1")
    port: int = int(os.getenv("DB_PORT", "3306"))
    user: str = os.getenv("DB_USER", "root")
    password: str = os.getenv("DB_PASS", "")
    database: str = os.getenv("DB_NAME", "film_database")

    # ALS hyperparameters
    factors: int = int(os.getenv("ALS_FACTORS", "64"))
    iterations: int = int(os.getenv("ALS_ITERATIONS", "25"))
    regularization: float = float(os.getenv("ALS_REG", "0.08"))
    alpha: float = float(os.getenv("ALS_ALPHA", "40"))

    # Recommendation generation
    top_k: int = int(os.getenv("TOP_K", "50"))
    candidate_multiplier: int = int(os.getenv("CANDIDATE_MULTIPLIER", "5"))
    fallback_pool_size: int = int(os.getenv("FALLBACK_POOL_SIZE", "300"))

    # Re-ranking weights. Keep ALS dominant; content/search only refines the order.
    als_score_weight: float = float(os.getenv("RERANK_ALS_WEIGHT", "0.75"))
    genre_boost_weight: float = float(os.getenv("RERANK_GENRE_WEIGHT", "0.12"))
    people_boost_weight: float = float(os.getenv("RERANK_PEOPLE_WEIGHT", "0.08"))
    popularity_boost_weight: float = float(os.getenv("RERANK_POPULARITY_WEIGHT", "0.03"))
    imdb_boost_weight: float = float(os.getenv("RERANK_IMDB_WEIGHT", "0.02"))
    recent_search_boost_weight: float = float(os.getenv("RERANK_SEARCH_WEIGHT", "0.04"))

    # Time-decay windows. Smaller value means faster decay.
    playback_decay_days: float = float(os.getenv("PLAYBACK_DECAY_DAYS", "60"))
    search_click_decay_days: float = float(os.getenv("SEARCH_CLICK_DECAY_DAYS", "14"))
    search_submit_decay_days: float = float(os.getenv("SEARCH_SUBMIT_DECAY_DAYS", "7"))

    # Safety/control
    clear_old_recommendations: bool = os.getenv("CLEAR_OLD_RECOMMENDATIONS", "1") == "1"
    model_version: str = os.getenv("MODEL_VERSION", "hybrid_als_v2")


class Interaction(NamedTuple):
    user_id: int
    title_id: int
    weight: float
    source: str


class TitleInfo(NamedTuple):
    title_id: int
    name: str
    original_name: str | None
    popularity: float
    imdb_score: float | None


# =============================================================================
# Utility functions
# =============================================================================


def get_conn(cfg: Settings):
    return pymysql.connect(
        host=cfg.host,
        port=cfg.port,
        user=cfg.user,
        password=cfg.password,
        database=cfg.database,
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=False,
        charset="utf8mb4",
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return utc_now()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def days_ago(dt: datetime | None) -> float:
    delta = utc_now() - as_utc(dt)
    return max(0.0, delta.total_seconds() / 86400.0)


def exp_decay(dt: datetime | None, half_life_like_days: float) -> float:
    """Simple exponential decay in [0, 1]."""
    if half_life_like_days <= 0:
        return 1.0
    return math.exp(-days_ago(dt) / half_life_like_days)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def safe_float(value, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_text(text: str | None) -> str:
    """Normalize Vietnamese/English text for lightweight keyword matching."""
    if not text:
        return ""
    text = text.strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =============================================================================
# Load base data
# =============================================================================


def load_public_titles(conn) -> dict[int, TitleInfo]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, name, original_name, popularity, imdb_score
            FROM titles
            WHERE is_public = 1
            """
        )
        rows = cur.fetchall()

    return {
        int(r["id"]): TitleInfo(
            title_id=int(r["id"]),
            name=r["name"] or "",
            original_name=r["original_name"],
            popularity=safe_float(r["popularity"]),
            imdb_score=safe_float(r["imdb_score"], default=None),
        )
        for r in rows
    }


def load_title_genres(conn) -> tuple[dict[int, set[int]], dict[int, str]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT tg.title_id, g.id AS genre_id, g.name, g.slug
            FROM title_genres tg
            JOIN genres g ON g.id = tg.genre_id
            JOIN titles t ON t.id = tg.title_id
            WHERE t.is_public = 1
            """
        )
        rows = cur.fetchall()

    title_genres: DefaultDict[int, set[int]] = defaultdict(set)
    genre_text: dict[int, str] = {}
    for r in rows:
        title_id = int(r["title_id"])
        genre_id = int(r["genre_id"])
        title_genres[title_id].add(genre_id)
        genre_text[genre_id] = normalize_text(f'{r["name"]} {r["slug"]}')
    return dict(title_genres), genre_text


def load_title_people(conn) -> tuple[dict[int, set[int]], dict[int, str]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.title_id, p.id AS person_id, p.name, p.also_known_as
            FROM credits c
            JOIN people p ON p.id = c.person_id
            JOIN titles t ON t.id = c.title_id
            WHERE t.is_public = 1
            """
        )
        rows = cur.fetchall()

    title_people: DefaultDict[int, set[int]] = defaultdict(set)
    people_text: dict[int, str] = {}
    for r in rows:
        title_id = int(r["title_id"])
        person_id = int(r["person_id"])
        title_people[title_id].add(person_id)
        people_text[person_id] = normalize_text(f'{r["name"]} {r.get("also_known_as") or ""}')
    return dict(title_people), people_text


def load_target_users(conn) -> list[int]:
    """Only generate personalized recommendations for users with at least one strong signal."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT user_id FROM favorites
            UNION
            SELECT DISTINCT user_id FROM ratings
            UNION
            SELECT DISTINCT user_id FROM reviews
            UNION
            SELECT DISTINCT user_id FROM playback_events
            UNION
            SELECT DISTINCT user_id FROM user_search_logs WHERE user_id IS NOT NULL
            """
        )
        return sorted(int(r["user_id"]) for r in cur.fetchall() if r["user_id"] is not None)


# =============================================================================
# Interaction weighting
# =============================================================================


def rating_weight(score_1_to_10: int) -> float:
    """Map rating 1..10 to implicit strength 0.2..2.8."""
    score = max(1, min(10, int(score_1_to_10)))
    return 0.2 + (score - 1) * (2.6 / 9)


def playback_weight(row: dict, cfg: Settings) -> float:
    """
    Convert aggregated playback behavior into one implicit interaction weight.

    Strong signals:
    - high max_progress_percent
    - ended event
    - repeated starts/sessions

    Weak/negative adjustment:
    - many playback errors, because the user may have stopped due to technical issues
    """
    max_progress = clamp(safe_float(row.get("max_progress_percent")), 0.0, 100.0)
    ended_count = int(row.get("ended_count") or 0)
    start_count = int(row.get("start_count") or 0)
    error_count = int(row.get("error_count") or 0)
    last_event_at = row.get("last_event_at")

    completion_score = max_progress / 100.0
    base = 1.8 * completion_score
    ended_bonus = 0.4 if ended_count > 0 or max_progress >= 90 else 0.0
    repeat_bonus = 0.2 * math.log1p(start_count)
    error_penalty = min(0.5, 0.15 * error_count)
    decay = exp_decay(last_event_at, cfg.playback_decay_days)

    weight = (base + ended_bonus + repeat_bonus - error_penalty) * decay
    return clamp(weight, 0.05, 3.0)


def search_click_weight(clicked_at: datetime | None, cfg: Settings) -> float:
    """Search click is useful, but weaker than watch/favorite/rating."""
    return 0.45 * exp_decay(clicked_at, cfg.search_click_decay_days)


def load_interactions(conn, cfg: Settings) -> list[Interaction]:
    interactions: list[Interaction] = []

    with conn.cursor() as cur:
        # 1) Favorites: very strong long-term preference
        cur.execute(
            """
            SELECT f.user_id, f.title_id
            FROM favorites f
            JOIN titles t ON t.id = f.title_id
            WHERE t.is_public = 1
            """
        )
        for r in cur.fetchall():
            interactions.append(Interaction(int(r["user_id"]), int(r["title_id"]), 3.0, "favorite"))

        # 2) Ratings: explicit preference
        cur.execute(
            """
            SELECT r.user_id, r.title_id, r.score
            FROM ratings r
            JOIN titles t ON t.id = r.title_id
            WHERE t.is_public = 1
            """
        )
        for r in cur.fetchall():
            interactions.append(
                Interaction(int(r["user_id"]), int(r["title_id"]), rating_weight(r["score"]), "rating")
            )

        # 3) Reviews: medium signal; review sentiment is not analyzed yet
        cur.execute(
            """
            SELECT rv.user_id, rv.title_id
            FROM reviews rv
            JOIN titles t ON t.id = rv.title_id
            WHERE t.is_public = 1
            """
        )
        for r in cur.fetchall():
            interactions.append(Interaction(int(r["user_id"]), int(r["title_id"]), 0.8, "review"))

        # 4) Playback: aggregate raw events into one user-title signal
        cur.execute(
            """
            SELECT
                pe.user_id,
                pe.title_id,
                MAX(COALESCE(pe.progress_percent, 0)) AS max_progress_percent,
                SUM(pe.event_type = 'ended') AS ended_count,
                SUM(pe.event_type = 'start') AS start_count,
                SUM(pe.event_type = 'error') AS error_count,
                MAX(pe.event_at) AS last_event_at
            FROM playback_events pe
            JOIN titles t ON t.id = pe.title_id
            WHERE pe.user_id IS NOT NULL
              AND t.is_public = 1
            GROUP BY pe.user_id, pe.title_id
            """
        )
        for r in cur.fetchall():
            weight = playback_weight(r, cfg)
            if weight > 0:
                interactions.append(Interaction(int(r["user_id"]), int(r["title_id"]), weight, "playback"))

        # 5) Search click: short-term intent, intentionally weak
        cur.execute(
            """
            SELECT usl.user_id, usl.clicked_title_id AS title_id, usl.clicked_at, usl.searched_at
            FROM user_search_logs usl
            JOIN titles t ON t.id = usl.clicked_title_id
            WHERE usl.user_id IS NOT NULL
              AND usl.source = 'click'
              AND usl.clicked_title_id IS NOT NULL
              AND t.is_public = 1
            """
        )
        for r in cur.fetchall():
            event_time = r.get("clicked_at") or r.get("searched_at")
            weight = search_click_weight(event_time, cfg)
            if weight > 0:
                interactions.append(Interaction(int(r["user_id"]), int(r["title_id"]), weight, "search_click"))

    return interactions


def aggregate_interactions(raw: Iterable[Interaction]) -> list[Interaction]:
    """Sum all signals for each user-title pair."""
    weights: DefaultDict[tuple[int, int], float] = defaultdict(float)
    sources: DefaultDict[tuple[int, int], set[str]] = defaultdict(set)

    for item in raw:
        if item.weight <= 0:
            continue
        key = (item.user_id, item.title_id)
        weights[key] += float(item.weight)
        sources[key].add(item.source)

    result: list[Interaction] = []
    for (user_id, title_id), weight in weights.items():
        # Cap prevents one title from dominating the user vector too much.
        capped = clamp(weight, 0.01, 6.0)
        source_label = "+".join(sorted(sources[(user_id, title_id)]))
        result.append(Interaction(user_id, title_id, capped, source_label))
    return result


# =============================================================================
# Matrix building and ALS training
# =============================================================================


def build_user_item_matrix(interactions: list[Interaction]):
    users = sorted({x.user_id for x in interactions})
    items = sorted({x.title_id for x in interactions})

    user2idx = {user_id: idx for idx, user_id in enumerate(users)}
    item2idx = {title_id: idx for idx, title_id in enumerate(items)}
    idx2user = {idx: user_id for user_id, idx in user2idx.items()}
    idx2item = {idx: title_id for title_id, idx in item2idx.items()}

    row = np.array([user2idx[x.user_id] for x in interactions], dtype=np.int32)
    col = np.array([item2idx[x.title_id] for x in interactions], dtype=np.int32)
    val = np.array([x.weight for x in interactions], dtype=np.float32)

    matrix = coo_matrix((val, (row, col)), shape=(len(users), len(items))).tocsr()
    return matrix, user2idx, item2idx, idx2user, idx2item


def train_als(cfg: Settings, user_item: csr_matrix) -> AlternatingLeastSquares:
    model = AlternatingLeastSquares(
        factors=cfg.factors,
        regularization=cfg.regularization,
        iterations=cfg.iterations,
        random_state=42,
    )
    confidence = (user_item * cfg.alpha).tocsr().astype(np.float32)
    model.fit(confidence)
    return model


# =============================================================================
# Re-ranking helpers
# =============================================================================


def build_user_profiles(
    interactions: list[Interaction],
    title_genres: dict[int, set[int]],
    title_people: dict[int, set[int]],
) -> tuple[dict[int, dict[int, float]], dict[int, dict[int, float]], dict[int, set[int]]]:
    user_genres: DefaultDict[int, DefaultDict[int, float]] = defaultdict(lambda: defaultdict(float))
    user_people: DefaultDict[int, DefaultDict[int, float]] = defaultdict(lambda: defaultdict(float))
    user_seen: DefaultDict[int, set[int]] = defaultdict(set)

    for x in interactions:
        user_seen[x.user_id].add(x.title_id)
        for genre_id in title_genres.get(x.title_id, set()):
            user_genres[x.user_id][genre_id] += x.weight
        for person_id in title_people.get(x.title_id, set()):
            user_people[x.user_id][person_id] += x.weight

    return (
        {u: dict(v) for u, v in user_genres.items()},
        {u: dict(v) for u, v in user_people.items()},
        dict(user_seen),
    )


def normalized_profile_match(profile: dict[int, float], candidate_features: set[int]) -> float:
    if not profile or not candidate_features:
        return 0.0
    total = sum(profile.values())
    if total <= 0:
        return 0.0
    matched = sum(profile.get(feature_id, 0.0) for feature_id in candidate_features)
    return clamp(matched / total, 0.0, 1.0)


def normalize_scores(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi):
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def load_recent_search_keywords(conn, cfg: Settings) -> dict[int, list[tuple[str, float]]]:
    """Load recent submit keywords for short-term intent boost only, not for ALS training."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT user_id, COALESCE(normalized_keyword, keyword) AS keyword, searched_at
            FROM user_search_logs
            WHERE user_id IS NOT NULL
              AND source = 'submit'
              AND COALESCE(normalized_keyword, keyword) <> ''
            ORDER BY searched_at DESC
            """
        )
        rows = cur.fetchall()

    result: DefaultDict[int, list[tuple[str, float]]] = defaultdict(list)
    for r in rows:
        keyword = normalize_text(r.get("keyword"))
        if not keyword:
            continue
        decay = exp_decay(r.get("searched_at"), cfg.search_submit_decay_days)
        if decay < 0.01:
            continue
        result[int(r["user_id"])].append((keyword, decay))

    # Keep only the most recent/useful keywords per user.
    return {user_id: items[:10] for user_id, items in result.items()}


def build_title_search_text(
    titles: dict[int, TitleInfo],
    title_genres: dict[int, set[int]],
    genre_text: dict[int, str],
    title_people: dict[int, set[int]],
    people_text: dict[int, str],
) -> dict[int, str]:
    text_by_title: dict[int, str] = {}
    for title_id, info in titles.items():
        parts = [normalize_text(info.name), normalize_text(info.original_name)]
        parts.extend(genre_text.get(gid, "") for gid in title_genres.get(title_id, set()))
        parts.extend(people_text.get(pid, "") for pid in title_people.get(title_id, set()))
        text_by_title[title_id] = " ".join(p for p in parts if p)
    return text_by_title


def recent_search_match_boost(user_keywords: list[tuple[str, float]], title_text: str) -> float:
    if not user_keywords or not title_text:
        return 0.0
    boost = 0.0
    for keyword, decay in user_keywords:
        if keyword and keyword in title_text:
            boost += decay
    return clamp(boost / max(1, len(user_keywords)), 0.0, 1.0)


def get_popular_candidates(titles: dict[int, TitleInfo], limit: int) -> list[int]:
    return [
        title_id
        for title_id, _ in sorted(
            titles.items(),
            key=lambda kv: (kv[1].popularity, kv[1].imdb_score or 0.0),
            reverse=True,
        )[:limit]
    ]


def recommend_from_als(
    model: AlternatingLeastSquares,
    user_idx: int,
    user_row: csr_matrix,
    idx2item: dict[int, int],
    n: int,
) -> dict[int, float]:
    if n <= 0:
        return {}

    recs = model.recommend(
        userid=user_idx,
        user_items=user_row,
        N=n,
        filter_already_liked_items=True,
    )

    scores: dict[int, float] = {}
    if isinstance(recs, tuple) and len(recs) == 2:
        item_indices, raw_scores = recs
        for item_idx, score in zip(item_indices, raw_scores):
            if int(item_idx) in idx2item:
                scores[idx2item[int(item_idx)]] = float(score)
    else:
        for item_idx, score in recs:
            if int(item_idx) in idx2item:
                scores[idx2item[int(item_idx)]] = float(score)
    return scores


def rerank_candidates(
    cfg: Settings,
    user_id: int,
    candidate_ids: Iterable[int],
    als_scores: dict[int, float],
    titles: dict[int, TitleInfo],
    title_genres: dict[int, set[int]],
    title_people: dict[int, set[int]],
    user_genres: dict[int, dict[int, float]],
    user_people: dict[int, dict[int, float]],
    recent_searches: dict[int, list[tuple[str, float]]],
    title_search_text: dict[int, str],
) -> list[tuple[int, float]]:
    candidate_ids = [title_id for title_id in dict.fromkeys(candidate_ids) if title_id in titles]
    als_norm = normalize_scores({title_id: als_scores.get(title_id, 0.0) for title_id in candidate_ids})
    pop_norm = normalize_scores({title_id: titles[title_id].popularity for title_id in candidate_ids})
    imdb_norm = normalize_scores({title_id: titles[title_id].imdb_score or 0.0 for title_id in candidate_ids})

    ranked: list[tuple[int, float]] = []
    for title_id in candidate_ids:
        genre_boost = normalized_profile_match(user_genres.get(user_id, {}), title_genres.get(title_id, set()))
        people_boost = normalized_profile_match(user_people.get(user_id, {}), title_people.get(title_id, set()))
        search_boost = recent_search_match_boost(
            recent_searches.get(user_id, []),
            title_search_text.get(title_id, ""),
        )

        final_score = (
            cfg.als_score_weight * als_norm.get(title_id, 0.0)
            + cfg.genre_boost_weight * genre_boost
            + cfg.people_boost_weight * people_boost
            + cfg.popularity_boost_weight * pop_norm.get(title_id, 0.0)
            + cfg.imdb_boost_weight * imdb_norm.get(title_id, 0.0)
            + cfg.recent_search_boost_weight * search_boost
        )
        ranked.append((title_id, float(final_score)))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


# =============================================================================
# Write recommendations
# =============================================================================


def write_recommendations(conn, rows: list[tuple[int, int, float]], cfg: Settings) -> None:
    with conn.cursor() as cur:
        if cfg.clear_old_recommendations:
            cur.execute("DELETE FROM user_recommendations")

        if rows:
            cur.executemany(
                """
                INSERT INTO user_recommendations(user_id, title_id, score, generated_at)
                VALUES (%s, %s, %s, NOW())
                ON DUPLICATE KEY UPDATE
                    score = VALUES(score),
                    generated_at = VALUES(generated_at)
                """,
                rows,
            )
    conn.commit()


# =============================================================================
# Main pipeline
# =============================================================================


def generate_recommendations(conn, cfg: Settings) -> list[tuple[int, int, float]]:
    titles = load_public_titles(conn)
    title_genres, genre_text = load_title_genres(conn)
    title_people, people_text = load_title_people(conn)
    target_users = load_target_users(conn)

    raw = load_interactions(conn, cfg)
    interactions = aggregate_interactions(raw)

    if not interactions:
        print("No training interactions found. Nothing to train.")
        return []

    user_item, user2idx, _item2idx, idx2user, idx2item = build_user_item_matrix(interactions)
    print(
        f"Training data: raw={len(raw)} | aggregated={len(interactions)} | "
        f"users={user_item.shape[0]} | items={user_item.shape[1]}"
    )

    model = train_als(cfg, user_item)

    user_genres, user_people, user_seen = build_user_profiles(interactions, title_genres, title_people)
    recent_searches = load_recent_search_keywords(conn, cfg)
    title_search_text = build_title_search_text(titles, title_genres, genre_text, title_people, people_text)
    popular_pool = get_popular_candidates(titles, cfg.fallback_pool_size)

    output: list[tuple[int, int, float]] = []
    candidate_n = max(cfg.top_k * cfg.candidate_multiplier, cfg.top_k)

    for user_id in target_users:
        if user_id not in user2idx:
            continue

        user_idx = user2idx[user_id]
        seen = user_seen.get(user_id, set())
        remaining = max(0, len(titles) - len(seen))
        if remaining <= 0:
            continue

        als_n = min(candidate_n, remaining)
        als_scores = recommend_from_als(model, user_idx, user_item[user_idx], idx2item, als_n)

        # Add popular/content fallback candidates to avoid too few recommendations on sparse data.
        candidates = list(als_scores.keys())
        for title_id in popular_pool:
            if title_id not in seen and title_id not in candidates:
                candidates.append(title_id)
            if len(candidates) >= candidate_n:
                break

        ranked = rerank_candidates(
            cfg=cfg,
            user_id=user_id,
            candidate_ids=candidates,
            als_scores=als_scores,
            titles=titles,
            title_genres=title_genres,
            title_people=title_people,
            user_genres=user_genres,
            user_people=user_people,
            recent_searches=recent_searches,
            title_search_text=title_search_text,
        )

        for title_id, score in ranked[: cfg.top_k]:
            output.append((user_id, title_id, score))

    return output


def main() -> None:
    cfg = Settings()
    t0 = time.time()
    print(f"Starting {cfg.model_version} with config: {cfg}")

    conn = get_conn(cfg)
    try:
        rows = generate_recommendations(conn, cfg)
        write_recommendations(conn, rows, cfg)
        print(f"Done. Wrote {len(rows)} rows to user_recommendations in {time.time() - t0:.2f}s")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
