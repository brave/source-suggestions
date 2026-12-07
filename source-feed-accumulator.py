import json
import os
import pathlib

import pandas as pd
from structlog import get_logger
from tqdm import tqdm

import config
from utils import download_file, upload_file

logger = get_logger()


HISTORY_COLUMNS = ['title', 'description', 'publish_time', 'publisher_id']
MIN_RETAINED_RATIO = 0.5


def history_path(lang_region):
    return os.path.join(config.OUTPUT_DIR, config.ARTICLE_HISTORY_FILE.format(LANG_REGION=lang_region))


def sanitize_articles_history(lang_region):
    df = pd.read_csv(history_path(lang_region), header=None, names=HISTORY_COLUMNS)
    df = df[df.publisher_id != 'publisher_id']
    df = df.drop_duplicates().dropna(subset=['title', 'publish_time', 'publisher_id'])
    cutoff_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=2*31)
    df = df[pd.to_datetime(df.publish_time, errors='coerce') > cutoff_date]
    df.to_csv(history_path(lang_region), index=False, header=False)
    return len(df)


def accumulate_articles(articles, lang_region):
    for i, article in tqdm(enumerate(articles)):
        title = article['title'].replace('\r', '').replace('\n', '').replace('"', '')
        description = article['description'].replace('\r', '').replace('\n', '').replace('"', '')
        publish_time = article['publish_time']
        publisher_id = article['publisher_id']

        with open(history_path(lang_region), "a") as f:
            f.write('"' + '","'.join([title, description, publish_time, publisher_id]) + '"\n')


for lang_region, model in config.LANG_REGION_MODEL_MAP:
    logger.info(f"Starting feeds accumulator for {lang_region}")

    feed_file = f'{config.FEED_JSON_FILE.format(LANG_REGION=lang_region)}.json'

    pathlib.Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    previous_rows = 0
    try:
        if not config.NO_DOWNLOAD:
            if not download_file(feed_file, config.PUB_S3_BUCKET, f"brave-today/{feed_file}"):
                logger.error(f"Feed {feed_file} not found. Skipping {lang_region}")
                continue
            if download_file(history_path(lang_region),
                             config.PUB_S3_BUCKET,
                             f"source-suggestions/{config.ARTICLE_HISTORY_FILE.format(LANG_REGION=lang_region)}"):
                with open(history_path(lang_region)) as f:
                    previous_rows = sum(1 for _ in f)
            else:
                logger.warning(f"No existing articles history for {lang_region}. Starting fresh.")

        with open(feed_file) as feeds:
            feeds_data = json.loads(feeds.read())

    except Exception as e:
        logger.exception(e)
        continue

    accumulate_articles(feeds_data, lang_region)
    logger.info("Finished feeds accumulator")

    logger.info("Start sanitizing articles_history...")
    final_rows = sanitize_articles_history(lang_region)
    logger.info("Finished sanitizing articles_history.", previous_rows=previous_rows, final_rows=final_rows)

    if previous_rows and final_rows < previous_rows * MIN_RETAINED_RATIO:
        logger.error("Articles history shrank too much. Skipping upload.",
                     previous_rows=previous_rows, final_rows=final_rows)
        continue

    if not config.NO_UPLOAD:
        upload_file(history_path(lang_region),
                    config.PUB_S3_BUCKET,
                    f"source-suggestions/{config.ARTICLE_HISTORY_FILE.format(LANG_REGION=lang_region)}")

    logger.info("Finished uploading articles_history.")
