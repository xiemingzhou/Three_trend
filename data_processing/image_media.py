"""Select event images from observed metadata, without model dependencies."""
from collections import Counter, defaultdict
import math
from pathlib import Path


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp', '.tif', '.tiff', '.avif'}


def indexed_files(folder, count):
    """Read direct numbered files only; missing/ambiguous indices stay empty."""
    try:
        paths = list(folder.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return [None] * count
    by_index = defaultdict(list)
    for path in paths:
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.stem.isdecimal():
            by_index[int(path.stem)].append(path)
    return [by_index[i][0] if len(by_index[i]) == 1 else None for i in range(count)]


class CascadeImages:
    """Resolve each observed event's URL list to at most one file per URL.

    Numbered files follow the producer's URL-list ordering convention. This
    does not certify that convention or the image's original collection time.
    A URL can reuse a file from any eligible observed event in this cascade;
    future and truncated events are never providers. No recursive directory
    traversal, cross-cascade search, or unconditional root-image substitution.
    """
    def __init__(self, data_dir, cascade_id, events, observation_seconds, max_seq, *, use_images=True):
        if (not math.isfinite(observation_seconds) or observation_seconds <= 0
                or isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < 1):
            raise ValueError('Require positive observation_seconds and integer max_seq')
        if not isinstance(use_images, bool):
            raise ValueError('use_images must be a boolean')
        photos = Path(data_dir) / 'photos'
        cid = str(cascade_id)
        if not events or len(events[0]) != 6 or str(events[0][0]) != cid:
            raise ValueError('Expected matching six-field root')
        rows = []
        for position, event in enumerate(events[:max_seq]):
            if position == 0:
                tid, uid, seconds, urls = event[0], event[1], 0., event[4]
            else:
                if len(event) != 8:
                    raise ValueError('Expected eight-field repost')
                tid, uid, seconds, urls = event[2], event[3], float(event[4]), event[6]
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError('Image event time must be finite and nonnegative')
            if seconds > observation_seconds:
                continue
            if not isinstance(urls, (list, tuple)) or not all(isinstance(url, str) for url in urls):
                raise ValueError('Expected media URL list, not a presence flag')
            if use_images and any(not str(value).isdecimal() for value in (tid, uid)):
                raise ValueError('Expected decimal tweet/user IDs')
            rows.append((position, str(tid), str(uid), tuple(urls)))
        if not use_images:
            # An explicit ablation, not failed downloads. Do not touch photos,
            # retain every event, and keep just one compatibility padding slot.
            self.slots = {position: [] for position, _, _, _ in rows}
            self.max_slots = 1
            self.stats = Counter(eligible_events=len(rows), images_disabled=1,
                                 disabled_declared_slots=sum(len(r[3]) for r in rows))
            return
        signatures = defaultdict(set)
        for _, _, uid, urls in rows:
            signatures[uid].add(urls)
        self.stats = Counter(eligible_events=len(rows),
                             declared_slots=sum(len(row[3]) for row in rows),
                             multi_media_observed_users=sum(len(v) > 1 for v in signatures.values()))
        url_files = {}
        # Root first, followed by observed event order. Stop probing redundant
        # user folders once all of the current event's URLs are already known.
        for _, tid, uid, urls in rows:
            if not urls or all(url in url_files for url in urls):
                continue
            nested = ([None] * len(urls) if len(signatures[uid]) != 1 else
                      indexed_files(photos / cid / uid, len(urls)))
            # Keep original flat photos/<tweet_id>/ samples usable. Only direct
            # files are inspected here too; a cascade's children are not images.
            flat = indexed_files(photos / tid, len(urls)) if any(p is None for p in nested) else nested
            for url, primary, fallback in zip(urls, nested, flat):
                path = primary if primary is not None else fallback
                if path is not None:
                    url_files.setdefault(url, path)
        self.slots = {position: [url_files.get(url) for url in urls]
                      for position, _, _, urls in rows}
        self.max_slots = max([1] + [len(paths) for paths in self.slots.values()])
        available = [p for paths in self.slots.values() for p in paths if p is not None]
        self.stats['missing_slots'] = self.stats['declared_slots'] - len(available)
        self.stats['events_with_missing_slots'] = sum(any(p is None for p in paths)
                                                    for paths in self.slots.values())
        self.stats['unique_image_files'] = len(set(available))
        self.stats['reused_slots'] = len(available) - len(set(available))

    def for_event(self, position):
        return self.slots.get(position, [])


def encode_image_slots(paths, max_photos, encode, cache):
    """Preserve missing positions as []; encode a reused physical path once."""
    if max_photos < 1 or len(paths) > max_photos:
        raise ValueError('Image slot capacity is stale; regenerate the global cache in a fresh directory')
    slots = [[] for _ in range(max_photos)]
    for index, path in enumerate(paths):
        if path is not None:
            if path not in cache:
                cache[path] = encode(path)
            slots[index] = cache[path]
    return slots
