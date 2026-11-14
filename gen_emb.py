import pickle
import random
import time
import os
from collections import Counter
from absl import app, flags
from tqdm import tqdm
from graphwave.graphwave import *
from cogdl.models.emb.netsmf import NetSMF
import pickle
# SentenceTransformer is unused; text features use AutoTokenizer/AutoModel below.
from transformers import BertTokenizer, BertModel
import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModel
import numpy as np
from cogdl.data import Graph
import torch
from torch_geometric.data import Data
from data_processing.image_media import CascadeImages, encode_image_slots
from data_processing.image_preprocessing import start_image_preprocessing, finish_image_preprocessing, IMAGE_METADATA
from data_processing.dataset_protocol import matches_dataset, graph_user_key, hashtag_eligible

FLAGS = flags.FLAGS
flags.DEFINE_integer('cg_emb_dim', 80, 'dim')
flags.DEFINE_integer('max_seq', 100, 'Max length of cascade sequence.')
flags.DEFINE_integer('num_s', 2, 'Number of s for spectral graph wavelets.')
flags.DEFINE_integer('observation_time', 10800, 'Observation time.')
flags.DEFINE_integer('prediction_time', 86400, 'Observation time.')
flags.DEFINE_string('data', 'data/Twitter/', 'Dataset path.')
flags.DEFINE_enum('dataset', '', ['', 'twitter', 'weibo', 'hashtag'],
                  'Explicit raw layout; empty preserves historical path-based selection.')
flags.DEFINE_enum('image_mode', 'enabled', ['enabled', 'disabled'],
                  'disabled keeps GNN/text/users/times but never reads photos or loads CLIP.')


num_cas = 0
max_photos = 0


def get_cascades_num(filepath):

    fr = open(filepath + 'datasets.pkl', 'rb')
    all_cascades, all_user_type, all_user_info = pickle.load(fr)
    valid_num = 0
    for key in tqdm(all_cascades):
        all_events = all_cascades[key]
        cas_num = 0
        for i in range(len(all_events)):
            event = all_events[i]

            if i == 0:
                cas_num += 1
            else:
                parent_tweet_id, parent_user_id, tweet_id, user_id, time_diff, text, photo,_ = event
                if time_diff <= FLAGS.observation_time:
                    cas_num += 1
        if cas_num >= 10:
            valid_num += 1
    print(f"valid cascades under observation {FLAGS.observation_time}: {valid_num}/{len(all_cascades)}")


def get_global_index_and_embedding(gg):
    ids = [graph_user_key(id, FLAGS.dataset, FLAGS.data) for id in gg.nodes()]
    if matches_dataset('weibo', FLAGS.dataset, FLAGS.data) and len(ids) != len(set(ids)):
        raise ValueError('Canonical Weibo user IDs collide; do not merge distinct raw graph nodes')
    id2row = dict()
    edges = []
    i = 0
    for id in ids:
        id2row[id] = i
        i += 1
    for edge in gg.edges():
        node1, node2 = (id2row[graph_user_key(uid, FLAGS.dataset, FLAGS.data)] for uid in edge)
        edges.append([node1, node2])

    tensor_edges = torch.tensor(edges).t()
    graph = Graph(edge_index=tensor_edges)
    print(f"nodes:  {len(gg.nodes())} ; edges: {len(gg.edges())}")
    model = NetSMF(int(FLAGS.cg_emb_dim / 2), 10, 1, 100, 10)
    gg_emb = model.forward(graph)

    return gg_emb, id2row


def get_max_photo_and_global_graph_and_label(filepath, seed):
    max_photos = 1
    image_stats = Counter()

    root_photo_num = 0
    retweet_photo_num = 0
    retweet_num = 0
    cascades_id_dataset_split = {}
    cascades_tweet_ids = []
    cascade_id = 0



    gg = nx.Graph()

    fr = open(filepath + 'datasets.pkl', 'rb')
    all_cascades, all_user_type, all_user_info = pickle.load(fr)
    hashtag = matches_dataset('hashtag', FLAGS.dataset, FLAGS.data)
    for key in tqdm(all_cascades):
        all_events = all_cascades[key]
        if hashtag and not hashtag_eligible(all_events, FLAGS.observation_time):
            continue


        images = CascadeImages(filepath, key, all_events, FLAGS.observation_time, FLAGS.max_seq,
                               use_images=FLAGS.image_mode == 'enabled', user_sequence=FLAGS.dataset == 'hashtag')
        max_photos = max(max_photos, images.max_slots)
        image_stats.update(images.stats)
        label = 0
        for i in range(len(all_events)):
            event = all_events[i]

            if i == 0:
                root_tweet_id, root_user_id, timestamps, root_text, root_photo,_ = event
                gg.add_node(root_user_id)

                if event[4]:
                    photo_list = images.for_event(i)
                    if any(path is not None for path in photo_list):
                        root_photo_num += 1
                continue


            parent_tweet_id, parent_user_id, tweet_id, user_id, time_diff, text, photo,_ = event

            if time_diff > FLAGS.observation_time:
                if time_diff <= FLAGS.prediction_time:
                    label += 1
                continue

            retweet_num += 1

            gg.add_edge(parent_user_id, user_id)


            if photo:
                photo_list = images.for_event(i)
                if any(path is not None for path in photo_list):
                    retweet_photo_num += 1


        cascades_id_dataset_split[all_events[0][0]] = [cascade_id, label]
        cascades_tweet_ids.append(all_events[0][0])
        cascade_id += 1


    random.seed(seed)
    random.shuffle(cascades_tweet_ids)

    for i in range(len(cascades_tweet_ids)):
        tweet_id = cascades_tweet_ids[i]
        if i < 0.7*len(cascades_tweet_ids):
            cascades_id_dataset_split[tweet_id].append('train')
        elif i < 0.85*len(cascades_tweet_ids):
            cascades_id_dataset_split[tweet_id].append('valid')
        else:
            cascades_id_dataset_split[tweet_id].append('test')
        i += 1

    print(f'Observed image selection: {dict(image_stats)}; max_photos={max_photos}')
    print("generate global graph")
    gg_emb, id2row = get_global_index_and_embedding(gg)
    print("generated")

    if matches_dataset('weibo', FLAGS.dataset, filepath):
        max_photos = 1

    with open(filepath + f"global_{FLAGS.observation_time}.pkl", 'wb') as f:
        pickle.dump((gg_emb, id2row, cascades_id_dataset_split, max_photos), f)

    return gg_emb, id2row, cascades_id_dataset_split, max_photos


def load_clip_image_encoder():
    # Disabled-image preprocessing must not load/download CLIP weights.
    from transformers import CLIPProcessor, CLIPModel
    model_image = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    model_image.eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def get_image_embedding(image_path):
        try:
            with Image.open(image_path) as image:
                rgb = image.convert('RGB')
        except (OSError, ValueError, Image.DecompressionBombError):
            if FLAGS.dataset == 'hashtag':
                print(f'Unreadable Hashtag image, masking slot: {image_path}', flush=True)
                return []
            raise
        with torch.no_grad():
            inputs = processor(images=rgb, return_tensors="pt")
            image_features = model_image.get_image_features(**inputs)
        if not torch.is_tensor(image_features):
            image_features = image_features.pooler_output
        assert tuple(image_features.shape) == (1, 512), image_features.shape
        assert torch.isfinite(image_features).all(), "Non-finite CLIP image features"
        return image_features.detach().cpu().numpy()

    return get_image_embedding


def write_all_cascades(filepath, gg_emb, id2row, cascades_id_dataset_split, max_photos, datasplit):

    cascade_global_data = list()
    cascade_local_data = list()
    cascade_time_data = list()
    cascade_user_data = list()
    cascade_text_data = list()
    cascade_image_data = list()

    cascade_id_data = list()
    cascade_label_data = list()

    cascade_pyG_data = list()

    with open(filepath + 'datasets.pkl', 'rb') as fr:
        all_cascades, all_user_type, all_user_info = pickle.load(fr)


    t_o = FLAGS.observation_time

    user_num = len(id2row)


    tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
    model_text = AutoModel.from_pretrained('bert-base-multilingual-cased')

    def get_text_embedding(text):
        inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
        outputs = model_text(**inputs)

        text_embedding = outputs.last_hidden_state[:, 0, :].detach().numpy()
        return text_embedding


    get_image_embedding = load_clip_image_encoder() if FLAGS.image_mode == 'enabled' else None

    image_stats = Counter()
    for key in tqdm(all_cascades):

        all_events = all_cascades[key]
        if key not in cascades_id_dataset_split:
            continue
        if cascades_id_dataset_split[key][2] != datasplit:
            continue
        images = CascadeImages(filepath, key, all_events, FLAGS.observation_time, FLAGS.max_seq,
                               use_images=FLAGS.image_mode == 'enabled', user_sequence=FLAGS.dataset == 'hashtag')
        image_stats.update(images.stats)
        image_embeddings = {}
        cascade_temp_global_data = list()
        cascade_temp_local_data = list()
        cascade_temp_time_data = list()
        cascade_temp_user_data = list()
        cascade_temp_text_data = list()
        cascade_temp_image_data = list()

        cascade_temp_pyG_data = [[] for _ in range(2)]


        cascade_g = nx.Graph()
        cascade_edge_list = []

        cascade_tweet_id = 0
        user_str_to_cascade_tweet_id = {}

        nodes_index = []

        for i in range(len(all_events)):

            event = all_events[i]

            tweet_image_data = [[] for i in range(max_photos)]


            if i == 0:
                root_tweet_id, root_user_id, timestamps, root_text, root_photo,_ = event


                cascade_temp_global_data.append(gg_emb[id2row[graph_user_key(root_user_id, FLAGS.dataset, filepath)]])
                user_str_to_cascade_tweet_id[root_tweet_id] = cascade_tweet_id
                cascade_tweet_id += 1
                cascade_g.add_node(user_str_to_cascade_tweet_id[root_tweet_id])
                nodes_index.append(user_str_to_cascade_tweet_id[root_tweet_id])
                if matches_dataset('weibo', FLAGS.dataset, filepath):
                    root_user_info = all_user_info[root_user_id]
                else:
                    root_user_info = all_user_info[root_user_id][0]

                root_user_type = all_user_type[root_user_id]
                cascade_temp_user_data.append([id2row[graph_user_key(root_user_id, FLAGS.dataset, filepath)], root_user_info[1], root_user_info[2], root_user_type])


                cascade_temp_time_data.append(0)


                temp_text_embedding = get_text_embedding(root_text)
                cascade_temp_text_data.append(temp_text_embedding)

                if event[4]:
                    tweet_image_data = encode_image_slots(
                        images.for_event(i), max_photos, get_image_embedding, image_embeddings)


                cascade_temp_image_data.append(tweet_image_data)
                continue


            parent_tweet_id, parent_user_id, tweet_id, user_id, time_diff, text, photo,_ = event

            if time_diff > FLAGS.observation_time:
                continue

            if i >= FLAGS.max_seq:
                continue


            cascade_temp_global_data.append(gg_emb[id2row[graph_user_key(user_id, FLAGS.dataset, filepath)]])


            user_str_to_cascade_tweet_id[tweet_id] = cascade_tweet_id
            cascade_tweet_id += 1
            edge = (user_str_to_cascade_tweet_id[parent_tweet_id], user_str_to_cascade_tweet_id[tweet_id], (1 - time_diff / t_o) )
            cascade_edge_list.append(edge)
            nodes_index.append(user_str_to_cascade_tweet_id[tweet_id])


            cascade_temp_pyG_data[0].append(user_str_to_cascade_tweet_id[parent_tweet_id])
            cascade_temp_pyG_data[1].append(user_str_to_cascade_tweet_id[tweet_id])

            if matches_dataset('weibo', FLAGS.dataset, filepath):
                user_info = all_user_info[user_id]
            else:
                user_info = all_user_info[user_id][0]
            user_type = all_user_type[user_id]
            cascade_temp_user_data.append(
                [id2row[graph_user_key(user_id, FLAGS.dataset, filepath)], user_info[1], user_info[2], user_type])


            cascade_temp_time_data.append(time_diff / t_o)


            temp_text_embedding = get_text_embedding(text)
            cascade_temp_text_data.append(temp_text_embedding)


            if photo:
                tweet_image_data = encode_image_slots(
                    images.for_event(i), max_photos, get_image_embedding, image_embeddings)


            cascade_temp_image_data.append(tweet_image_data)


        cascade_g.add_weighted_edges_from(cascade_edge_list)
        nodes_index_unique = list(set(nodes_index))
        nodes_index_unique.sort(key=nodes_index.index)

        d = FLAGS.cg_emb_dim / (4 * FLAGS.num_s)
        if FLAGS.cg_emb_dim % 4 != 0:
            raise ValueError
        chi, _, _ = graphwave_alg(cascade_g, np.linspace(0, 100, int(d)),
                                  taus='auto', verbose=False,
                                  nodes_index=nodes_index_unique,
                                  nb_filters=FLAGS.num_s)

        for node in nodes_index:
            cascade_temp_local_data.append(chi[nodes_index_unique.index(node)])

        if cascade_temp_pyG_data[0]:
            pyG = Data(edge_index=torch.tensor([cascade_temp_pyG_data[0], cascade_temp_pyG_data[1]], dtype=torch.long))
        else:

            pyG = Data(edge_index=torch.tensor([[0], [0]], dtype=torch.long))


        cascade_global_data.append(cascade_temp_global_data)
        cascade_local_data.append(cascade_temp_local_data)
        cascade_time_data.append(cascade_temp_time_data)
        cascade_user_data.append(cascade_temp_user_data)
        cascade_text_data.append(cascade_temp_text_data)
        cascade_image_data.append(cascade_temp_image_data)

        cascade_id_data.append(cascades_id_dataset_split[key][0])
        cascade_label_data.append(cascades_id_dataset_split[key][1])

        cascade_pyG_data.append(pyG)


    mask_image_data = []

    for i in range(len(cascade_image_data)):
        mask_tweet = []
        for j in range(len(cascade_image_data[i])):
            mask_temp = []
            for v in range(len(cascade_image_data[i][j])):
                image_slot = cascade_image_data[i][j][v]
                if isinstance(image_slot, list) and len(image_slot) == 0:
                    cascade_image_data[i][j][v] = np.zeros((1, 512))
                    mask_temp.append(0)
                else:
                    mask_temp.append(1)

            mask_tweet.append(mask_temp)
        mask_image_data.append(mask_tweet)

    print(f"len:{datasplit}:  {len(cascade_global_data)}")
    print(f'Observed image selection ({datasplit}): {dict(image_stats)}')

    with open(FLAGS.data + f"{datasplit}_t{FLAGS.observation_time}_s{FLAGS.max_seq}.pkl", 'wb') as f:
        pickle.dump((cascade_global_data, cascade_local_data, cascade_pyG_data, cascade_time_data, cascade_user_data,
                     cascade_text_data, cascade_image_data, cascade_id_data, cascade_label_data,
                     max_photos, user_num, mask_image_data), f)


def main(argv):
    time_start = time.time()
    print(FLAGS.data)
    outputs = [IMAGE_METADATA, f'global_{FLAGS.observation_time}.pkl'] + [
        f'{split}_t{FLAGS.observation_time}_s{FLAGS.max_seq}.pkl' for split in ('train', 'valid', 'test')]
    existing = [name for name in outputs if os.path.exists(os.path.join(FLAGS.data, name))]
    if existing:
        raise FileExistsError(f'Use a fresh dataset directory for the new image layout; existing caches: {existing}')
    image_record = start_image_preprocessing(FLAGS.data, FLAGS.image_mode,
        FLAGS.observation_time, FLAGS.prediction_time, FLAGS.max_seq)
    print(f'Image mode: {FLAGS.image_mode}; metadata: {IMAGE_METADATA}')
    gg_emb, id2row, cascades_id_dataset_split, max_photos = \
        get_max_photo_and_global_graph_and_label(FLAGS.data, seed=0)

    print(max_photos)
    print('Processing time: {:.2f}s'.format(time.time() - time_start))
    print('Start writing test set into file.')
    write_all_cascades(FLAGS.data, gg_emb, id2row, cascades_id_dataset_split, max_photos, datasplit='test')
    print('Start writing train set into file.')
    write_all_cascades(FLAGS.data, gg_emb, id2row, cascades_id_dataset_split, max_photos, datasplit='train')
    print('Start writing val set into file.')
    write_all_cascades(FLAGS.data, gg_emb, id2row, cascades_id_dataset_split, max_photos, datasplit='valid')
    finish_image_preprocessing(FLAGS.data, image_record)
    print('Processing time: {:.2f}s'.format(time.time() - time_start))


if __name__ == '__main__':
    app.run(main)
