"""Record and validate media ablation provenance without changing pickle schemas."""
import json
from pathlib import Path

from .future_labels import file_source


IMAGE_METADATA = 'image_preprocessing.json'
SCHEMA = 'image_preprocessing_v1'


def start_image_preprocessing(data_dir, image_mode, observation, prediction, max_seq):
    if image_mode not in ('enabled', 'disabled'):
        raise ValueError('Unknown image mode')
    record = {'schema': SCHEMA, 'status': 'IN_PROGRESS', 'image_mode': image_mode,
              'source': file_source(Path(data_dir) / 'datasets.pkl'),
              'observation_seconds': observation, 'prediction_seconds': prediction,
              'max_seq': max_seq}
    with (Path(data_dir) / IMAGE_METADATA).open('x', encoding='utf-8') as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    return record


def finish_image_preprocessing(data_dir, record):
    # Only successful completion of all three splits may mark this run complete.
    record = {**record, 'status': 'COMPLETE'}
    path = Path(data_dir) / IMAGE_METADATA
    temporary = path.with_suffix('.json.tmp')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def read_image_preprocessing(data_dir, source, task, max_seq):
    path = Path(data_dir) / IMAGE_METADATA
    if not path.exists():
        return None  # Historical caches remain usable, but mode is unrecorded.
    with path.open(encoding='utf-8') as handle:
        record = json.load(handle)
    if (record.get('schema') != SCHEMA or record.get('status') != 'COMPLETE'
            or record.get('image_mode') not in ('enabled', 'disabled')):
        raise ValueError('Image preprocessing metadata is incomplete/unsupported')
    if any(record['source'][key] != source[key] for key in ('sha256', 'bytes')):
        raise ValueError('Image preprocessing and target raw sources differ')
    if (record['observation_seconds'] != task['observation_seconds']
            or record['prediction_seconds'] != task['prediction_seconds']
            or record['max_seq'] != max_seq):
        raise ValueError('Image preprocessing time/sequence configuration differs')
    return record
