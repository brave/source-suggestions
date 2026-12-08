import logging
import mimetypes
import os
from urllib.parse import urlparse

import boto3
import numpy as np
from botocore.exceptions import ClientError

import config

boto_session = boto3.Session()
s3_client = boto_session.client('s3')


def output_path(filename):
    return os.path.join(config.OUTPUT_DIR, filename)


def history_path(lang_region):
    return output_path(config.ARTICLE_HISTORY_FILE.format(LANG_REGION=lang_region))


class InvalidS3Bucket(Exception):
    pass


def upload_file(file_name, bucket, object_name=None):
    if object_name is None:
        object_name = file_name
    try:
        content_type = mimetypes.guess_type(file_name)[0] or 'binary/octet-stream'
        s3_client.upload_file(file_name, bucket, object_name, ExtraArgs={
            'GrantRead': f'id={config.BRAVE_TODAY_CLOUDFRONT_CANONICAL_ID}',
            'GrantFullControl': f'id={config.BRAVE_TODAY_CANONICAL_ID}',
            'ContentType': content_type
        })

    except ClientError as e:
        logging.error(e)
        return False
    return True


def download_file(file_name, bucket, object_name=None):
    if object_name is None:
        object_name = file_name

    try:
        s3_client.download_file(bucket, object_name, file_name)

    except ClientError as e:
        if e.response.get('Error', {}).get('Code') in ('404', 'NoSuchKey'):
            logging.error(e)
            return False
        raise
    return True


def _hostname(url):
    if not url:
        return ''
    if '//' not in url:
        url = '//' + url
    return (urlparse(url).hostname or '').lower()


def is_excluded_source(source):
    for key in ('site_url', 'feed_url'):
        host = _hostname(source.get(key))
        for domain in config.EXCLUDED_DOMAINS:
            if host == domain or host.endswith('.' + domain):
                return True
    return False


def filter_excluded_sources(sources_data):
    return [s for s in sources_data if not is_excluded_source(s)]


def clean_source_similarity_file(sources_data, sources_sim_data):
    sources_id = {sources.get("publisher_id") for sources in sources_data}

    cleaned = {}
    for s_id, suggestions in sources_sim_data.items():
        if s_id not in sources_id:
            continue
        cleaned[s_id] = [s for s in suggestions if s["source"] in sources_id]

    return cleaned


def get_source_id_for_title(title, sources_df):
    return sources_df[sources_df.publisher_name == title].publisher_id.to_numpy()[0]
