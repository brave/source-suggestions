import json
import math
import pathlib

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from structlog import get_logger
from tqdm import tqdm

import config
from embeddings import (EMBEDDING_DIMENSIONALITY,
                        compute_source_representation_from_articles,
                        compute_source_similarity)
from utils import (clean_source_similarity_file, download_file,
                   filter_excluded_sources, get_source_id_for_title,
                   history_path, output_path,
                   upload_file)

logger = get_logger()


# Compute similarity matrix for all existing LANG_REGION pairs
for lang_region, model_name in config.LANG_REGION_MODEL_MAP:
    logger.info(
        f"Started computing similarity matrix for {lang_region} using {model_name}")

    pathlib.Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    try:

        if not config.NO_DOWNLOAD:
            if not download_file(history_path(lang_region),
                                 config.PUB_S3_BUCKET,
                                 f"source-suggestions/{config.ARTICLE_HISTORY_FILE.format(LANG_REGION=lang_region)}"):
                logger.error(f"Articles history not found for {lang_region}. Skipping.")
                continue

        sources_file = f'{config.SOURCES_JSON_FILE.format(LANG_REGION=lang_region)}.json'

        if not config.NO_DOWNLOAD:
            if not download_file(sources_file, config.PUB_S3_BUCKET, sources_file):
                logger.error(f"{sources_file} not found. Skipping {lang_region}.")
                continue

        with open(sources_file) as sources:
            sources_data = json.loads(sources.read())

    except Exception as e:
        logger.exception(e)
        continue

    total_sources = len(sources_data)
    sources_data = filter_excluded_sources(sources_data)
    logger.info(f"Excluded {total_sources - len(sources_data)} sources")
    sources_df = pd.json_normalize(sources_data)
    total_sources = len(sources_df)
    sources_df = sources_df.dropna(subset=['publisher_id'])
    duplicated = sources_df.publisher_id.duplicated(keep='first')
    if duplicated.any():
        logger.warning(f"Dropping duplicate publisher ids for {lang_region}",
                       duplicates=sources_df[duplicated].publisher_id.tolist())
    sources_df = sources_df[~duplicated].reset_index(drop=True)
    if len(sources_df) != total_sources:
        logger.warning(f"Sources reduced from {total_sources} to {len(sources_df)} for {lang_region}")
    sources_df["source_representation"] = np.nan

    articles_df = pd.read_csv(history_path(lang_region),
                              header=None, names=['title', 'description', 'timestamp', 'publisher_id'])
    articles_df = articles_df[articles_df.publisher_id != 'publisher_id']

    logger.info("Loading Embedding Model...")
    model = SentenceTransformer(model_name)
    logger.info(f"Model ({model_name}) loaded")

    logger.info("Building sources embeddings...")
    publisher_ids = sources_df.publisher_id.to_numpy()
    logger.info(f"Publisher ids size: {publisher_ids.size}")

    # For each publisher, compute source representations from all stored
    # articles for that publisher.
    reprs = np.zeros((publisher_ids.size, EMBEDDING_DIMENSIONALITY))
    publisher_names = sources_df.publisher_name.to_numpy()
    has_repr = np.zeros(publisher_ids.size, dtype=bool)
    for i, publisher_id in tqdm(enumerate(publisher_ids)):
        reprs[i, :] = compute_source_representation_from_articles(
            articles_df, publisher_id, model)
        has_repr[i] = reprs[i, :].any()
        if not has_repr[i]:
            logger.warning(
                f"Source {publisher_names[i]} has no articles. Skipping...")

    valid_ratio = has_repr.mean() if has_repr.size else 0.0
    if valid_ratio < config.MINIMUM_VALID_SOURCES_RATIO:
        logger.error(f"Too few sources with embeddings for {lang_region}. Skipping output.",
                     valid_sources=int(has_repr.sum()), total_sources=int(has_repr.size))
        continue

    logger.info(f"Computing sources representations for {lang_region}")
    sources_representation = pd.DataFrame({'publisher_id': publisher_ids})
    sources_representation = pd.concat(
        [sources_representation, pd.DataFrame(reprs)], axis=1)
    sources_representation.to_csv(
        output_path(f'{config.SOURCE_EMBEDDINGS.format(LANG_REGION=lang_region)}.csv'), header=None)
    logger.info("Finished building source embeddings.")

    # For each source pair, compute pair similarity
    sim_matrix = np.zeros((publisher_ids.size, publisher_ids.size))
    for i in range(publisher_ids.size):
        if not has_repr[i]:
            continue
        for j in range(i + 1, publisher_ids.size):
            if not has_repr[j]:
                continue
            repr_i = reprs[i]
            repr_j = reprs[j]
            sim = compute_source_similarity(repr_i, repr_j)
            sim_matrix[i, j] = sim
            sim_matrix[j, i] = sim
    logger.info("Finished computing similarity matrix. Outputting results...")

    # Produce T10 (top10) output files. T10_HR stands for Human Readable and
    # exists for debugging purposes.
    publisher_titles = sources_df.publisher_name.to_numpy()
    logger.info(f"Publisher titles size: {publisher_titles.size}")
    top10_dictionary = {}
    top10_dictionary_human_readable = {}
    for i, feed in enumerate(publisher_titles):
        sources_ranking = []
        source_id = publisher_ids[i]
        if not has_repr[i]:
            continue

        for j in range(sim_matrix.shape[0]):
            if i == j or not has_repr[j] or math.isnan(sim_matrix[i, j]) or sim_matrix[i, j] == 0.5:
                continue
            sources_ranking.append((publisher_titles[j], sim_matrix[i, j], publisher_ids[j]))

        # Sort sources by descending similarity score
        sources_ranking.sort(key=lambda x: -x[1])

        # Only include suggestion if within 10% of the best match's score
        top_similarity_score = 0.0
        if sources_ranking:
            top_similarity_score = sources_ranking[0][1]
        similarity_cutoff = config.SIMILARITY_CUTOFF_RATIO * top_similarity_score
        top10_dictionary[source_id] = [{'source': source[2], 'score': source[1]}
                                       for
                                       source in sources_ranking[:10] if source[1] > similarity_cutoff]
        top10_dictionary_human_readable[feed] = [{'source': source[0], 'score': source[1]} for source in
                                                 sources_ranking[:10] if source[1] > similarity_cutoff]

    logger.info("Removing un-matched sources")
    top10_dictionary = clean_source_similarity_file(
        sources_data, top10_dictionary)

    logger.info("Outputting sources similarities files")
    with open(output_path(f'{config.SOURCE_SIMILARITY_T10.format(LANG_REGION=lang_region)}.json'), 'w') as f:
        json.dump(top10_dictionary, f)
    with open(output_path(f'{config.SOURCE_SIMILARITY_T10_HR.format(LANG_REGION=lang_region)}.json'), 'w') as f:
        json.dump(top10_dictionary_human_readable, f)

    logger.info("Script has finished running.")

    if not config.NO_UPLOAD:
        upload_file(output_path(f'{config.SOURCE_SIMILARITY_T10.format(LANG_REGION=lang_region)}.json'),
                    config.PUB_S3_BUCKET,
                    f"source-suggestions/{config.SOURCE_SIMILARITY_T10.format(LANG_REGION=lang_region)}.json")

        upload_file(
            output_path(f'{config.SOURCE_SIMILARITY_T10_HR.format(LANG_REGION=lang_region)}.json'),
            config.PUB_S3_BUCKET,
            f"source-suggestions/{config.SOURCE_SIMILARITY_T10_HR.format(LANG_REGION=lang_region)}.json")

        upload_file(output_path(f'{config.SOURCE_EMBEDDINGS.format(LANG_REGION=lang_region)}.csv'),
                    config.PUB_S3_BUCKET,
                    f"source-suggestions/{config.SOURCE_EMBEDDINGS.format(LANG_REGION=lang_region)}.csv")
