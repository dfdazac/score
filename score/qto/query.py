import argparse
import collections
import logging
import os
import os.path as osp
import pickle
from collections import defaultdict
import random
import time
from pprint import pprint
import yaml

from sklearn.metrics import ndcg_score
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
import scipy.stats as stats
import wandb

from score.qto.dataset import TestDataset, InfiniteDataLoaderIterator
from score.qto.model import KGReasoning
from score.qto.util import (
    PreferenceEmbeddingAnalyzer,
    flatten_query,
    set_global_seed,
)

print(  )

query_name_dict = {
    ('e', ('r',)): '1p',
    ('e', ('r', 'r')): '2p',
    ('e', ('r', 'r', 'r')): '3p',
    (('e', ('r',)), ('e', ('r',))): '2i',
    (('e', ('r',)), ('e', ('r',)), ('e', ('r',))): '3i',
    ((('e', ('r',)), ('e', ('r',))), ('r',)): 'ip',
    (('e', ('r', 'r')), ('e', ('r',))): 'pi',
    (('e', ('r',)), ('e', ('r', 'n'))): '2in',
    (('e', ('r',)), ('e', ('r',)), ('e', ('r', 'n'))): '3in',
    ((('e', ('r',)), ('e', ('r', 'n'))), ('r',)): 'inp',
    (('e', ('r', 'r')), ('e', ('r', 'n'))): 'pin',
    (('e', ('r', 'r', 'n')), ('e', ('r',))): 'pni',
    (('e', ('r',)), ('e', ('r',)), ('u',)): '2u-DNF',
    ((('e', ('r',)), ('e', ('r',)), ('u',)), ('r',)): 'up-DNF',

    ('e', ('r', 'r', 'r', 'r')): '4p',
    ('e', ('r', 'r', 'r', 'r', 'r')): '5p',
    (('e', ('r',)), ('e', ('r',)), ('e', ('r',)), ('e', ('r',))): '4i',
    ((('e', ('r', 'n')), ('e', ('r', 'n'))), ('n',)): '2u-DM',
    ((('e', ('r', 'n')), ('e', ('r', 'n'))), ('n', 'r')): 'up-DM',
}
name_answer_dict = {'1p': ['e', ['r',], 'e'],
                    '2p': ['e', ['r', 'e', 'r'], 'e'],
                    '3p': ['e', ['r', 'e', 'r', 'e', 'r'], 'e'],
                    '2i': [['e', ['r',], 'e'], ['e', ['r',], 'e'], 'e'],
                    '3i': [['e', ['r',], 'e'], ['e', ['r',], 'e'], ['e', ['r',], 'e'], 'e'],
                    'ip': [[['e', ['r',], 'e'], ['e', ['r',], 'e'], 'e'], ['r',], 'e'],
                    'pi': [['e', ['r', 'e', 'r'], 'e'], ['e', ['r',], 'e'], 'e'],
                    '2in': [['e', ['r',], 'e'], ['e', ['r', 'n'], 'e'], 'e'],
                    '3in': [['e', ['r',], 'e'], ['e', ['r',], 'e'], ['e', ['r', 'n'], 'e'], 'e'],
                    'inp': [[['e', ['r',], 'e'], ['e', ['r', 'n'], 'e'], 'e'], ['r',], 'e'],
                    'pin': [['e', ['r', 'e', 'r'], 'e'], ['e', ['r', 'n'], 'e'], 'e'],
                    'pni': [['e', ['r', 'e', 'r', 'n'], 'e'], ['e', ['r',], 'e'], 'e'],
                    '2u-DNF': [['e', ['r',], 'e'], ['e', ['r',], 'e'], ['u',], 'e'],
                    'up-DNF': [[['e', ['r',], 'e'], ['e', ['r',], 'e'], ['u',], 'e'], ['r',], 'e'],
                }
name_query_dict = {value: key for key, value in query_name_dict.items()}
all_tasks = list(name_query_dict.keys())
espace = 9
rspace = 11


def load_config_from_yaml(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def merge_config_with_args(args, config, parser_defaults):
    """Merge YAML config with command line arguments. Command line args take precedence."""
    if config is None:
        return args
    
    # Convert args namespace to dict for easier manipulation
    args_dict = vars(args)
    
    for key, value in config.items():
        # Only update if the argument wasn't explicitly set (i.e., it's still the default value)
        if key in args_dict and args_dict[key] == parser_defaults.get(key):
            # Convert string values to appropriate types based on parser defaults
            if key in parser_defaults:
                default_type = type(parser_defaults[key])
                if default_type == bool:
                    # Handle boolean values specially
                    if isinstance(value, str):
                        args_dict[key] = value.lower() in ('true', '1', 'yes', 'on')
                    else:
                        args_dict[key] = bool(value)
                elif default_type in (int, float, str):
                    args_dict[key] = default_type(value)
                else:
                    args_dict[key] = value
            else:
                args_dict[key] = value
    
    return argparse.Namespace(**args_dict)


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description='Training and Testing Knowledge Graph Embedding Models',
        usage='train.py [<args>] [-h | --help]'
    )

    parser.add_argument('--do_train', action='store_true', help="do train")
    parser.add_argument('--do_valid', action='store_true', help="do valid")
    parser.add_argument('--do_test', action='store_true', help="do test")
    parser.add_argument('--do_cp', action='store_true', help="do cardinality prediction")
    parser.add_argument('--path', action='store_true', help="do interpretation study")
    parser.add_argument('--wandb', action='store_true', help="log to wandb")
    parser.add_argument('--notes', default=None, type=str, help="notes for wandb")
    parser.add_argument('--test_run', action='store_true', help="run on a small dataset")
    parser.add_argument('--save_scores', action='store_true', help="save query scores for all entities")
    parser.add_argument(
        '--analyze-embeddings',
        action='store_true',
        help="measure how well ComplEx embeddings recover text-derived preference clusters",
    )

    parser.add_argument('--num_epochs', default=1000, type=int, help='number of training epochs')
    parser.add_argument('--valid_frequency', default=5000, type=int, help='validation frequency in training steps')
    parser.add_argument('--batch_size', default=32, type=int, help='training batch size')
    parser.add_argument('--lr', default=0.001, type=float, help='learning rate')

    parser.add_argument('--data_path', type=str, default=None, help="KG data path")
    parser.add_argument('--kbc_path', type=str, default=None, help="kbc model path")
    parser.add_argument('--checkpoint', type=str, default=None, help="checkpoint path")
    parser.add_argument('--test_batch_size', default=1, type=int, help='valid/test batch size')
    parser.add_argument('-cpu', '--cpu_num', default=0, type=int, help="used to speed up torch.dataloader")
    
    parser.add_argument('--nentity', type=int, default=0, help='DO NOT MANUALLY SET')
    parser.add_argument('--nrelation', type=int, default=0, help='DO NOT MANUALLY SET')
    parser.add_argument('--fraction', type=int, default=1, help='fraction the entity to save gpu memory usage')
    parser.add_argument('--thrshd', type=float, default=0.001, help='thrshd for neural adjacency matrix')
    parser.add_argument('--neg_scale', type=int, default=1, help='scaling neural adjacency matrix for negation')
    parser.add_argument('--force_training_edges', action='store_true', help='set scores for edges in training graph to 1')
    
    parser.add_argument('--tasks', default='1p.2p.3p.2i.3i.ip.pi.2in.3in.inp.pin.pni.2u-DNF.up-DNF', type=str, help="tasks connected by dot, refer to the BetaE paper for detailed meaning and structure of each task")
    parser.add_argument('--seed', default=12345, type=int, help="random seed")
    parser.add_argument('-evu', '--evaluate_union', default="DNF", type=str, choices=['DNF', 'DM'], help='the way to evaluate union queries, transform it to disjunctive normal form (DNF) or use the De Morgan\'s laws (DM)')

    parser.add_argument("--preference", default="none", choices=["positive", "negative", "mixed", "none"], help="preference type")
    parser.add_argument("--preference_mode", default="target", choices=["target", "full"],
                        help="target evaluates preferences on target variable, full includes intermediate variables")
    parser.add_argument("--session-version", default=2, type=int, choices=[2, 3],
                        help="preference-session schema version to load (default: 2)")
    parser.add_argument('--reranker',
                        default='nqr',
                        type=str,
                        choices=['default', 'random', 'greedy', 'cosine', 'cosine_mean', 'ranknet', 'nqr', 'score'],
                        help='reranker method')

    # Cosine hyperparameters
    parser.add_argument('--alpha', default=0.5, type=float, help="Alpha_p parameter for the cosine similarity reranker")
    parser.add_argument('--beta', default=0.0, type=float, help="Alpha_n parameter for the cosine similarity reranker")

    # SCORE hyperparameters
    parser.add_argument('--wp', default=1.0, type=float, help="weight for positive preferences")
    parser.add_argument('--wn', default=1.0, type=float, help="weight for negative preferences")
    parser.add_argument('--noise-fraction', default=0.0, type=float,
                        help="fraction of preference labels to flip in each session")

    parser.add_argument('--preference_embedding', default="none", choices=["none", "mean", "selfattn"], help="preference embedding method")
    parser.add_argument("--num_layers", default=2, choices=[1, 2], type=int, help="Number of layers for the preference embedding")
    parser.add_argument("--activation", default="relu", choices=["relu", "elu"], help="Activation function for the reranking network")
    parser.add_argument("--margin", default=0.1, type=float, help="margin for the nqr reranker")
    parser.add_argument("--kl_weight", default=1.0, type=float, help="kl divergence weight")
    parser.add_argument('--config', type=str, default=None, help='path to YAML config file')
    
    # Parse arguments first to get config path
    parsed_args = parser.parse_args(args)
    
    # If no config file specified, return parsed args as-is
    if parsed_args.config is None:
        return parsed_args
    
    # Load YAML config
    try:
        config = load_config_from_yaml(parsed_args.config)
    except FileNotFoundError:
        print(f"Error: Config file '{parsed_args.config}' not found.")
        exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing YAML config file: {e}")
        exit(1)
    
    # Get default values by creating a parser with no arguments
    default_args = parser.parse_args([])
    parser_defaults = vars(default_args)
    
    # Merge config with parsed arguments
    merged_args = merge_config_with_args(parsed_args, config, parser_defaults)
    
    return merged_args


def log_metrics(mode, metrics, file_pointer):
    for metric in metrics:
        logging.info('%s %s: %f' % (mode, metric, metrics[metric]))
        print('%s %s: %f' % (mode, metric, metrics[metric]))
        file_pointer.write('%s %s: %f\n' % (mode, metric, metrics[metric]))


def read_triples(filenames, nrelation, datapath):
    adj_list = [[] for i in range(nrelation)]
    edges_all = set()
    edges_vt = set()
    for filename in filenames:
        with open(filename) as f:
            for line in f.readlines():
                h, r, t = line.strip().split('\t')
                adj_list[int(r)].append((int(h), int(t)))
    for filename in ['valid.txt', 'test.txt']:
        with open(os.path.join(datapath, filename)) as f:
            for line in f.readlines():
                h, r, t = line.strip().split('\t')
                edges_all.add((int(h), int(r), int(t)))
                edges_vt.add((int(h), int(r), int(t)))
    with open(os.path.join(datapath, "train.txt")) as f:
        for line in f.readlines():
            h, r, t = line.strip().split('\t')
            edges_all.add((int(h), int(r), int(t)))

    return adj_list, edges_all, edges_vt


def compute_metrics(embedding, hard_answers, easy_answers, queries_unflatten):
    device = embedding.device
    order = torch.argsort(embedding, dim=-1, descending=True)
    ranking = torch.argsort(order)
    # eval
    hard_answers = hard_answers[queries_unflatten[0]]
    easy_answers = easy_answers[queries_unflatten[0]]
    num_hard = len(hard_answers)
    num_easy = len(easy_answers)
    cur_ranking = ranking[list(easy_answers) + list(hard_answers)]

    cur_ranking, indices = torch.sort(cur_ranking)
    masks_hard = indices >= num_easy
    masks_easy = indices < num_easy
    answer_list = torch.arange(num_hard + num_easy).to(torch.float).to(device)
    cur_ranking = cur_ranking - answer_list + 1  # filtered setting
    cur_ranking_hard = cur_ranking[masks_hard]  # take indices that belong to the hard answers
    cur_ranking_easy = cur_ranking[masks_easy]  # take indices that belong to the easy answers

    mrr_hard = torch.mean(1. / cur_ranking_hard).item()
    h1_hard = torch.mean((cur_ranking_hard <= 1).to(torch.float)).item()
    h3_hard = torch.mean((cur_ranking_hard <= 3).to(torch.float)).item()
    h10_hard = torch.mean((cur_ranking_hard <= 10).to(torch.float)).item()
    mrr_easy = torch.mean(1. / cur_ranking_easy).item()
    h1_easy = torch.mean((cur_ranking_easy <= 1).to(torch.float)).item()
    h3_easy = torch.mean((cur_ranking_easy <= 3).to(torch.float)).item()
    h10_easy = torch.mean((cur_ranking_easy <= 10).to(torch.float)).item()
    if num_easy == 0:
        mrr_easy, h1_easy, h3_easy, h10_easy = 1, 1, 1, 1

    return {
            'mrr_hard': mrr_hard,
            'hits@1_hard': h1_hard,
            'hits@3_hard': h3_hard,
            'hits@10_hard': h10_hard,
            'num_hard_answer': num_hard,
            'mrr_easy': mrr_easy,
            'hits@1_easy': h1_easy,
            'hits@3_easy': h3_easy,
            'hits@10_easy': h10_easy,
            'num_easy_answer': num_easy,
        }

def train(model, args, tasks, device, output_path):
    '''
    Train model on dataloader
    '''
    queries, answers, _, sessions = load_data(args, tasks, "train")
    queries = flatten_query(queries)
    train_dataset = TestDataset(queries, sessions, args.nentity, args.nrelation)

    valid_queries, valid_hard_answers, valid_easy_answers, valid_sessions = load_data(args, tasks, "valid")
    valid_queries = flatten_query(valid_queries)
    valid_dataset = TestDataset(valid_queries, valid_sessions, args.nentity, args.nrelation)

    test_queries, test_hard_answers, test_easy_answers, test_sessions = load_data(args, tasks, "test")
    test_queries = flatten_query(test_queries)
    test_dataset = TestDataset(test_queries, test_sessions, args.nentity, args.nrelation)

    if args.test_run:
        train_dataset = torch.utils.data.Subset(valid_dataset, range(10))

        valid_dataset = train_dataset

        test_dataset = valid_dataset
        test_hard_answers, test_easy_answers = valid_hard_answers, valid_easy_answers

    dataloader = DataLoader(
        train_dataset,
        batch_size=1,
        num_workers=args.cpu_num,
        collate_fn=TestDataset.collate_fn,
        shuffle=True
    )
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=args.test_batch_size,
        num_workers=args.cpu_num,
        collate_fn=TestDataset.collate_fn
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        num_workers=args.cpu_num,
        collate_fn=TestDataset.collate_fn
    )

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Disable gradients for KG embeddings
    for p in model.kbc_model.parameters():
        p.requires_grad = False

    batch_preference_losses = []
    batch_answer_losses = []
    for epoch in range(1, args.num_epochs + 1):
        train_bar = tqdm(range(len(dataloader)), desc=f"Epoch {epoch}/{args.num_epochs}", mininterval=1)
        iterator = iter(dataloader)
        finished = False
        num_batches = 0
        while not finished:
            batch_scores = []
            batch_positives = []
            batch_positive_ids = []
            batch_negatives = []
            batch_negative_ids = []
            batch_preferences = []
            batch_labels = []
            num_preferences = random.randint(1, 10)
            i = 0
            while len(batch_scores) < args.batch_size:
                try:
                    flat_queries, queries, query_structures, sessions = next(iterator)
                except StopIteration:
                    finished = True
                    break

                # We only train with queries that have a preference in the target position
                sessions = sessions[0][-1]
                if len(sessions) == 0:
                    continue

                flat_queries = torch.tensor(flat_queries, device=device)
                scores, *_ = model.embed_query(flat_queries, query_structures[0], 0)
                batch_scores.append(scores)

                # Pick a random session
                positives, negatives, pos_implicit_answers, neg_implicit_answers = random.choice(sessions)
                batch_positives.extend(pos_implicit_answers)
                batch_positive_ids.extend([i] * len(pos_implicit_answers))
                batch_negatives.extend(neg_implicit_answers)
                batch_negative_ids.extend([i] * len(neg_implicit_answers))

                # Pick a random mix of positive and negative feedback and cap it at num_preferences
                combined = [(item, 1) for item in positives] + [(item, 0) for item in negatives]
                sampled = random.sample(combined, min(num_preferences, len(combined)))
                preferences, labels = zip(*sampled)

                batch_preferences.append(torch.tensor(preferences, device=device))
                batch_labels.append(torch.tensor(labels, device=device))
                i += 1

            if len(batch_scores) == 0:
                break

            train_bar.update(len(batch_scores))

            batch_scores = torch.cat(batch_scores)
            batch_preferences = pad_sequence(batch_preferences, batch_first=True, padding_value=-1)
            batch_labels = pad_sequence(batch_labels, batch_first=True, padding_value=-1)
            batch_positives = torch.tensor(batch_positives, device=device)
            batch_negatives = torch.tensor(batch_negatives, device=device)
            batch_positive_ids = torch.tensor(batch_positive_ids, device=device)
            batch_negative_ids = torch.tensor(batch_negative_ids, device=device)
            # and something similar for batch_inputs and batch_labels, once this is ready, we can do the following
            preference_loss, answer_loss, deltas = model.reranking_loss(
                batch_preferences,
                batch_labels,
                batch_scores,
                (batch_positives, batch_positive_ids),
                (batch_negatives, batch_negative_ids),
                use_nqr=args.reranker == "nqr"
            )
            loss = preference_loss + args.kl_weight * answer_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_preference_losses.append(preference_loss.item())
            batch_answer_losses.append(answer_loss.item())
            num_batches += 1

            if num_batches % 100 == 0:
                delta_dict = {}
                for delta_type, delta in zip(("pos", "neg", "random"), deltas):
                    delta_dict[f"{delta_type}_delta_min"] = delta.min().item()
                    delta_dict[f"{delta_type}_delta_max"] = delta.max().item()
                    delta_dict[f"{delta_type}_delta_mean"] = delta.mean().item()

                wandb.log({"preference_loss": torch.tensor(batch_preference_losses).mean().item(),
                           "answer_loss": torch.tensor(batch_answer_losses).mean().item(),
                           "loss": loss.item(),
                           **delta_dict})
                batch_preference_losses = []
                batch_answer_losses = []

        train_bar.close()
    #     if epoch % args.valid_frequency == 0:
    #         all_metrics = evaluate(model, valid_hard_answers, valid_easy_answers, args, valid_dataloader, query_name_dict, device, output_path, "valid", preference="mixed")
    #         wandb.log({f"valid_{k}": v for k, v in all_metrics.items() if "cumulative" in k})
    #
    # all_metrics = evaluate(model, test_hard_answers, test_easy_answers, args, test_dataloader, query_name_dict, device, output_path, "test", preference="mixed")
    # wandb.log({f"test_{k}": v for k, v in all_metrics.items() if "cumulative" in k})
    torch.save(model.state_dict(), osp.join(output_path, f'{wandb.run.id}-model.pt'))


def compute_ndcg(relevance_scores, predicted_scores, k_values=(10, 100)):
    results = {}
    for k in k_values:
        results[f"ndcg@{k}"] = ndcg_score(relevance_scores, predicted_scores, k=k, ignore_ties=False)
    return results


def add_preference_label_noise(labels, noise_fraction):
    """Flip a reproducibly sampled fraction of the labels in one session."""
    if noise_fraction <= 0:
        return labels

    noisy_labels = list(labels)
    num_flips = int(noise_fraction * len(noisy_labels) + 0.5)
    for index in random.sample(range(len(noisy_labels)), num_flips):
        noisy_labels[index] = 1 - noisy_labels[index]
    return noisy_labels


def make_session_feedback(preferences, preference_type):
    """Construct one capped feedback sequence from a v3 variable partition."""
    positives = list(preferences["positive"])
    negatives = list(preferences["negative"])
    if preference_type == "positive":
        return positives[:10], [1] * min(10, len(positives))
    if preference_type == "negative":
        return negatives[:10], [0] * min(10, len(negatives))
    if preference_type == "mixed":
        positive_feedback = positives[:5]
        negative_feedback = negatives[:5]
        feedback = [entity for pair in zip(positive_feedback, negative_feedback)
                    for entity in pair]
        labels = [label for pair in zip([1] * len(positive_feedback),
                                        [0] * len(negative_feedback))
                  for label in pair]
        return feedback, labels
    raise ValueError(f"Unknown preference type {preference_type}")


@torch.inference_mode()
def evaluate_v3(model: KGReasoning, hard_answers, easy_answers, args, dataloader,
                query_name_dict, device, output_path, mode, preference):
    """Evaluate joint x/y preference sessions generated by session schema v3."""
    average_metrics = defaultdict(float)
    all_metrics = defaultdict(float)
    results = defaultdict(list)
    reranked_delta = defaultdict(lambda: defaultdict(list))
    total_metrics_over_time = defaultdict(lambda: defaultdict(list))
    query_to_ranking = defaultdict(dict)
    processed_query_count = 0

    for flat_queries, queries, query_structures, sessions in tqdm(
            dataloader, desc=f"Evaluating v3 on {mode} - preference: {preference}", mininterval=1):
        joint_sessions = sessions[0]
        if not joint_sessions:
            raise ValueError("No v3 sessions found for query")

        flat_queries = torch.LongTensor(flat_queries).to(device)
        scores, _, _ = model.embed_query(flat_queries, query_structures[0], 0)
        scores = scores.squeeze()
        initial_metrics = compute_metrics(scores, hard_answers, easy_answers, queries)
        query_easy_answers = list(easy_answers[queries[0]])
        query_hard_answers = list(hard_answers[queries[0]])

        if args.save_scores:
            query_to_ranking[query_name_dict[query_structures[0]]][queries[0]] = scores.tolist()

        query_cumulative_metrics = defaultdict(float)
        for session_index, session in enumerate(joint_sessions):
            if not isinstance(session, dict):
                raise ValueError("v3 sessions must be dictionaries with preferences and answer partitions")
            partitions = session.get("preferences")
            if not isinstance(partitions, dict) or set(partitions) != {0, 1}:
                raise ValueError("v3 session preferences must contain exactly positions 0 and 1")
            if any(not isinstance(partitions[position], dict)
                   or "positive" not in partitions[position]
                   or "negative" not in partitions[position]
                   for position in (0, 1)):
                raise ValueError("each v3 preference position requires positive and negative entity lists")

            positive_answers = list(session.get("positive_answers", []))
            negative_answers = list(session.get("negative_answers", []))
            if not positive_answers or not negative_answers:
                raise ValueError("v3 sessions require non-empty positive_answers and negative_answers")

            # 0 = unrelated, 1 = hard but non-preferred, 2 = strict preferred.
            relevance_scores = torch.zeros_like(scores, dtype=torch.long)
            relevance_scores[negative_answers] = 1
            relevance_scores[positive_answers] = 2
            keep_mask = torch.ones_like(scores, dtype=torch.bool)
            keep_mask[query_easy_answers] = False
            if not torch.all(relevance_scores[query_hard_answers] >= 1):
                raise ValueError("v3 answer partitions must cover all hard answers")
            if not torch.all(keep_mask[query_hard_answers]):
                raise ValueError("v3 hard answers may not overlap easy answers")

            rel_eval = relevance_scores[keep_mask].unsqueeze(0).cpu()
            base_metrics = dict(initial_metrics)
            base_metrics.update(compute_ndcg(rel_eval, scores[keep_mask].unsqueeze(0).cpu()))

            feedback_by_position = {}
            interaction_count = None
            for position in (0, 1):
                feedback, labels = make_session_feedback(partitions[position], preference)
                # Corruption is deliberately sampled per variable, not once for
                # the joint interaction, so x and y have independent label noise.
                labels = add_preference_label_noise(labels, args.noise_fraction)
                if not feedback:
                    raise ValueError(
                        f"v3 {preference} feedback is empty for variable position {position}"
                    )
                feedback_by_position[position] = (feedback, labels)
                interaction_count = (len(feedback) if interaction_count is None
                                     else min(interaction_count, len(feedback)))

            # Both variables advance together.  A longer feedback list never
            # gives one variable more evidence than the other in a v3 session.
            if interaction_count is None or interaction_count == 0:
                raise ValueError("v3 session has no synchronized feedback interactions")

            cumulative_metrics = defaultdict(float)
            session_trajectory = defaultdict(list)
            last_pairwise_accuracy = None
            last_metrics = None
            for step in range(interaction_count):
                if args.reranker == "default":
                    session_scores = scores
                else:
                    constrained_feedback = {
                        position: (
                            torch.tensor(feedback[:step + 1], device=device),
                            torch.tensor(labels[:step + 1], device=device),
                        )
                        for position, (feedback, labels) in feedback_by_position.items()
                    }
                    session_scores, _, _ = model.embed_query(
                        flat_queries, query_structures[0], 0,
                        preference=constrained_feedback,
                        preference_reranker="score",
                    )
                    session_scores = session_scores.squeeze()

                positive_scores = session_scores[positive_answers].unsqueeze(1)
                negative_scores = session_scores[negative_answers].unsqueeze(0)
                last_pairwise_accuracy = (positive_scores > negative_scores).float().mean().item()
                cumulative_metrics["pairwise_accuracy"] += last_pairwise_accuracy
                session_trajectory["pairwise_accuracy"].append(last_pairwise_accuracy)

                last_metrics = compute_metrics(session_scores, hard_answers, easy_answers, queries)
                last_metrics.update(compute_ndcg(
                    rel_eval, session_scores[keep_mask].unsqueeze(0).cpu()
                ))
                for metric, value in last_metrics.items():
                    if metric.startswith("num"):
                        continue
                    absolute_delta = value - base_metrics[metric]
                    relative_delta = absolute_delta / (1.0 if base_metrics[metric] == 0 else base_metrics[metric])
                    cumulative_metrics[metric] += value
                    cumulative_metrics[f"{metric}_delta"] += relative_delta
                    session_trajectory[metric].append(value)
                    session_trajectory[f"{metric}_delta"].append(relative_delta)
                    if step == interaction_count - 1:
                        reranked_delta[query_structures[0]][metric].append(absolute_delta)

                if args.reranker == "default":
                    break

            effective_length = 1 if args.reranker == "default" else interaction_count
            for metric, value in cumulative_metrics.items():
                query_cumulative_metrics[metric] += value / effective_length

            label = f"{query_name_dict[query_structures[0]]}s0s1"
            for metric, values in session_trajectory.items():
                total_metrics_over_time[label][metric].append(values)

            base_metrics.update({
                f"cumulative_{metric}": value / len(joint_sessions)
                for metric, value in query_cumulative_metrics.items()
            })

        sim_query_structure = (query_structures[0], "s0s1")
        if sim_query_structure not in query_name_dict:
            query_name_dict[sim_query_structure] = f"{query_name_dict[query_structures[0]]}s0s1"
        results[sim_query_structure].append(base_metrics)

        processed_query_count += 1
        if args.test_run and processed_query_count == 10:
            break

    metrics = collections.defaultdict(lambda: collections.defaultdict(int))
    for query_structure, query_results in results.items():
        for metric in query_results[0]:
            if metric in ("num_hard_answer", "num_easy_answer"):
                continue
            metrics[query_structure][metric] = sum(
                result[metric] for result in query_results
            ) / len(query_results)
        metrics[query_structure]["num_queries"] = len(query_results)

    if args.save_scores:
        for structure, rankings_dict in query_to_ranking.items():
            scores_output_path = osp.join(output_path, "query-scores", structure)
            os.makedirs(scores_output_path)
            with open(osp.join(scores_output_path, "qto_scores.pkl"), "wb") as file_pointer:
                pickle.dump(rankings_dict, file_pointer)

    num_query_structures = 0
    with open(osp.join(output_path, f"all_metrics_{mode}_{preference}.txt"), "w") as file_pointer:
        for query_structure, structure_metrics in metrics.items():
            log_metrics(mode + " " + query_name_dict[query_structure], structure_metrics, file_pointer)
            for metric, value in structure_metrics.items():
                all_metrics[f"{query_name_dict[query_structure]}_{metric}"] = value
                if metric != "num_queries":
                    average_metrics[metric] += value
            num_query_structures += 1

    with open(osp.join(output_path, f"average_metrics_{mode}_{preference}.txt"), "w") as file_pointer:
        for metric in average_metrics:
            average_metrics[metric] /= num_query_structures
            all_metrics[f"average_{metric}"] = average_metrics[metric]
        log_metrics(f"{mode} average", average_metrics, file_pointer)

    with open(osp.join(output_path, f"p_values_{mode}_{preference}.txt"), "w") as file_pointer:
        for query_structure, structure_deltas in reranked_delta.items():
            p_values = {}
            for metric, deltas in structure_deltas.items():
                try:
                    _, p_values[metric] = stats.wilcoxon(deltas, alternative="two-sided")
                except ValueError:
                    p_values[metric] = float("nan")
            log_metrics(f"{mode} delta p_value {query_name_dict[query_structure]}", p_values, file_pointer)

    with open(osp.join(output_path, f"metrics_over_time_{mode}_{preference}.pkl"), "wb") as file_pointer:
        pickle.dump(dict(total_metrics_over_time), file_pointer)

    return all_metrics


@torch.inference_mode()
def evaluate(model: KGReasoning, hard_answers, easy_answers, args, dataloader, query_name_dict, device, output_path, mode, preference):
    '''
    Evaluate queries in dataloader
    '''
    if args.session_version == 3:
        return evaluate_v3(
            model, hard_answers, easy_answers, args, dataloader,
            query_name_dict, device, output_path, mode, preference
        )

    average_metrics = defaultdict(float)
    all_metrics = defaultdict(float)
    results = defaultdict(list)
    reranked_delta = defaultdict(lambda: defaultdict(list))

    use_mean_cosine = args.reranker == "cosine_mean"

    evaluate_preferences = args.preference != "none"
    embedding_analyzer = None
    if args.analyze_embeddings:
        embedding_analyzer = PreferenceEmbeddingAnalyzer(
            model.kbc_model.embeddings[0].weight
        )

    total_metrics_over_10_steps = defaultdict(list)
    query_to_ranking = defaultdict(dict)

    processed_query_count = 0

    for flat_queries, queries, query_structures, sessions in tqdm(dataloader, desc=f"Evaluating on {mode} - preference: {preference}", mininterval=1):
        sessions = sessions[0]
        if evaluate_preferences and len(sessions) == 0:
            raise ValueError("No sessions found for query")

        flat_queries = torch.LongTensor(flat_queries).to(device)
        scores, _, exec_query = model.embed_query(flat_queries, query_structures[0], 0)
        scores = scores.squeeze()
        initial_metrics = compute_metrics(scores, hard_answers, easy_answers, queries)

        if args.save_scores:
            query_to_ranking[query_name_dict[query_structures[0]]][queries[0]] = scores.tolist()

        if evaluate_preferences:
            processed_query_count += 1
            query_easy_answers = list(easy_answers[queries[0]])
            query_hard_answers = list(hard_answers[queries[0]])

            for pos_id, variable_position_sessions in enumerate(sessions):
                if args.preference_mode == "target" and pos_id < (len(sessions) - 1):
                    continue

                # Some queries have no sessions in some positions
                if len(variable_position_sessions) == 0:
                    continue

                query_cumulative_metrics = defaultdict(float)
                base_metrics = dict(initial_metrics)

                for session_index, session in enumerate(variable_position_sessions):
                    positives, negatives, pos_implicit_answers, neg_implicit_answers = session
                    analysis_row = None
                    if embedding_analyzer is not None:
                        analysis_row = embedding_analyzer.analyze_session(
                            query_name_dict[query_structures[0]],
                            queries[0],
                            pos_id,
                            session_index,
                            positives,
                            negatives,
                        )

                    # relevance: 0 = unknown/incorrect, 1 = hard (less preferred), 2 = hard (preferred)
                    relevance_scores = torch.zeros_like(scores, dtype=torch.long)
                    relevance_scores[neg_implicit_answers] = 1
                    relevance_scores[pos_implicit_answers] = 2

                    # Remove easy answers from NDCG evaluation (known in the graph)
                    keep_mask = torch.ones_like(scores, dtype=torch.bool)
                    keep_mask[query_easy_answers] = False

                    assert torch.all(relevance_scores[query_hard_answers] >= 1)
                    assert torch.all(keep_mask[query_hard_answers])

                    # Slice to filtered candidates: hard answers + all remaining unknowns
                    rel_eval = relevance_scores[keep_mask].unsqueeze(0).cpu()
                    scores_eval = scores[keep_mask].unsqueeze(0).cpu()

                    base_metrics.update(compute_ndcg(rel_eval, scores_eval))

                    if preference == "positive":
                        session_feedback = positives[:10]
                        session_labels = [1] * len(session_feedback)
                    elif preference == "negative":
                        session_feedback = negatives[:10]
                        session_labels = [0] * len(session_feedback)
                    elif preference == "mixed":
                        pos_feedback = positives[:5]
                        neg_feedback = negatives[:5]
                        pos_labels = [1] * len(pos_feedback)
                        neg_labels = [0] * len(neg_feedback)

                        session_feedback = [i for pair in zip(pos_feedback, neg_feedback) for i in pair]
                        session_labels = [i for pair in zip(pos_labels, neg_labels) for i in pair]
                    else:
                        raise ValueError(f"Unknown preference type {preference}")

                    session_labels = add_preference_label_noise(
                        session_labels, args.noise_fraction
                    )

                    cumulative_metrics = defaultdict(float)
                    metrics_over_10_steps = defaultdict(list)
                    for t in range(len(session_feedback)):
                        # Rerank embedding scores based on preferences
                        preferences = torch.tensor(session_feedback[:t+1], device=device)
                        labels = torch.tensor(session_labels[:t+1], device=device)
                        if args.reranker == "default":
                            session_scores = scores
                        elif args.reranker in ("cosine", "cosine_mean"):
                            if (args.reranker == "cosine_mean"
                                    and args.preference_mode == "full"
                                    and len(sessions) > 1
                                    and pos_id < (len(sessions) - 1)):
                                session_scores, *_ = model.embed_query(
                                    flat_queries, query_structures[0], 0,
                                    preference=(preferences, labels),
                                    apply_at=pos_id,
                                    preference_reranker="cosine_mean",
                                    alpha=args.alpha,
                                    beta=args.beta
                                )
                                session_scores = session_scores.squeeze()
                            else:
                                session_scores = model.rerank_cosine(
                                    scores, preferences, labels,
                                    args.alpha, args.beta, use_mean_cosine
                                )
                        elif args.reranker in ("ranknet", "nqr"):
                            session_scores = model.rerank_nqr(scores, preferences, labels)
                        elif args.reranker == "score":
                            # Recomputing the whole query again is only required for queries with intermediate variables
                            # and when feedback on them is provided
                            if len(sessions) > 1 and pos_id < (len(sessions) - 1):
                                session_scores, *_ = model.embed_query(flat_queries, query_structures[0], 0,
                                                                       preference=(preferences, labels),
                                                                       apply_at=pos_id)
                                session_scores = session_scores.squeeze()
                            else:
                                session_scores = model.rerank_score(scores, preferences, labels)
                        else:
                            raise ValueError(f"Unknown reranker {args.reranker}")

                        # Compute pairwise accuracy after reranking
                        pos_scores = session_scores[pos_implicit_answers].unsqueeze(1)
                        neg_scores = session_scores[neg_implicit_answers].unsqueeze(0)
                        pairwise_accuracy = (pos_scores > neg_scores).float().mean().item()
                        cumulative_metrics["pairwise_accuracy"] += pairwise_accuracy

                        instant_metrics = compute_metrics(session_scores, hard_answers, easy_answers, queries)

                        scores_eval = session_scores[keep_mask].unsqueeze(0).cpu()
                        instant_metrics.update(compute_ndcg(rel_eval, scores_eval))

                        for metric in instant_metrics:
                            if metric.startswith('num'):
                                continue
                            absolute_delta = instant_metrics[metric] - base_metrics[metric]
                            relative_delta = absolute_delta / (1.0 if base_metrics[metric] == 0 else base_metrics[metric])
                            cumulative_metrics[f"{metric}"] += instant_metrics[metric]
                            cumulative_metrics[f"{metric}_delta"] += relative_delta
                            if t < 10 <= len(session_feedback):
                                if t == 0:
                                    metrics_over_10_steps[metric].append(base_metrics[metric])
                                metrics_over_10_steps[metric].append(instant_metrics[metric])
                                metrics_over_10_steps[f"{metric}_delta"].append(relative_delta)

                            if t == len(session_feedback) - 1:
                                reranked_delta[query_structures[0]][metric].append(absolute_delta)

                        if t < 10 <= len(session_feedback):
                            metrics_over_10_steps['pairwise_accuracy'].append(pairwise_accuracy)

                        if args.reranker == "default":
                            break

                    if analysis_row is not None:
                        embedding_analyzer.add_performance(
                            analysis_row,
                            len(session_feedback),
                            pairwise_accuracy,
                            instant_metrics,
                        )

                    for metric in cumulative_metrics:
                        if args.reranker == "default":
                            session_length = 1
                        else:
                            session_length = len(session_feedback)
                        query_cumulative_metrics[metric] += cumulative_metrics[metric] / session_length

                    for metric in metrics_over_10_steps:
                        total_metrics_over_10_steps[metric].append(metrics_over_10_steps[metric])

                for metric, value in query_cumulative_metrics.items():
                    base_metrics[f"cumulative_{metric}"] = value / len(variable_position_sessions)

                sim_query_structure = (query_structures[0], f"s{pos_id}")
                if sim_query_structure not in query_name_dict:
                    query_name_dict[sim_query_structure] = f"{query_name_dict[query_structures[0]]}s{pos_id}"
                results[sim_query_structure].append(base_metrics)

            if args.test_run and processed_query_count == 10:
                break
        else:
            results[query_structures[0]].append(initial_metrics)

    metrics = collections.defaultdict(lambda: collections.defaultdict(int))
    for query_structure in results:
        for metric in results[query_structure][0].keys():
            if metric in ['num_hard_answer', 'num_easy_answer']:
                continue
            metrics[query_structure][metric] = sum([result[metric] for result in results[query_structure]])/len(results[query_structure])
        metrics[query_structure]['num_queries'] = len(results[query_structure])

    if args.save_scores:
        for structure, rankings_dict in query_to_ranking.items():
            scores_output_path = osp.join(output_path, "query-scores", structure)
            os.makedirs(scores_output_path)
            with open(osp.join(scores_output_path, "qto_scores.pkl"), "wb") as f:
                pickle.dump(rankings_dict, f)
    
    num_query_structures = 0
    num_queries = 0
    with open(osp.join(output_path, f'all_metrics_{mode}_{preference}.txt'), "w") as f:
        for query_structure in metrics:
            log_metrics(mode + " " + query_name_dict[query_structure],
                        metrics[query_structure],
                        file_pointer=f)
            for metric in metrics[query_structure]:
                all_metrics["_".join([query_name_dict[query_structure], metric])] = metrics[query_structure][metric]
                if metric != 'num_queries':
                    average_metrics[metric] += metrics[query_structure][metric]
            num_queries += metrics[query_structure]['num_queries']
            num_query_structures += 1

    with open(osp.join(output_path, f'average_metrics_{mode}_{preference}.txt'), "w") as f:
        for metric in average_metrics:
            average_metrics[metric] /= num_query_structures
            all_metrics["_".join(["average", metric])] = average_metrics[metric]
        log_metrics('%s average'%mode, average_metrics, file_pointer=f)

    if evaluate_preferences:
        with open(osp.join(output_path, f"p_values_{mode}_{preference}.txt"), "w") as f:
            for query_structure in reranked_delta:
                p_values_dict = dict()
                for metric, deltas in reranked_delta[query_structure].items():
                    _, p_value = stats.wilcoxon(deltas, alternative="two-sided")
                    p_values_dict[metric] = p_value
                log_metrics(f"{mode} delta p_value {query_name_dict[query_structure]}", p_values_dict, file_pointer=f)

        with open(osp.join(output_path, f'metrics_over_time_{mode}_{preference}.pkl'), 'wb') as f:
            pickle.dump(total_metrics_over_10_steps, f)

    if embedding_analyzer is not None:
        embedding_analyzer.write_csv(
            osp.join(output_path, f"embedding_analysis_{mode}_{preference}.csv")
        )

    return all_metrics


def load_data(args, tasks, split):
    """Load queries and remove queries not in tasks for the given split ("valid" or "test")."""
    logging.info(f"Loading {split} data")

    queries = pickle.load(open(os.path.join(args.data_path, f"{split}-queries.pkl"), 'rb'))
    if split == "train":
        easy_answers = pickle.load(open(os.path.join(args.data_path, f"train-answers.pkl"), 'rb'))
        hard_answers = None
    else:
        hard_answers = pickle.load(open(os.path.join(args.data_path, f"{split}-hard-answers.pkl"), 'rb'))
        easy_answers = pickle.load(open(os.path.join(args.data_path, f"{split}-easy-answers.pkl"), 'rb'))
    sessions_path = osp.join(args.data_path, f"{split}-sessions-v{args.session_version}.pkl")
    if osp.exists(sessions_path):
        sessions = pickle.load(open(sessions_path, "rb"))
    else:
        sessions = dict()

    query_structures = list(queries.keys())
    for structure in query_structures:
        if query_name_dict[structure] not in tasks:
            queries.pop(structure)
        elif args.preference != "none" or args.analyze_embeddings:
            queries[structure] = {q for q in queries[structure] if q in sessions}

    return queries, hard_answers, easy_answers, sessions


def evaluate_split(args, tasks, split, model, query_name_dict, device, output_path, preference):
    queries, hard_answers, easy_answers, sessions = load_data(args, tasks, split)
    queries = flatten_query(queries)
    dataloader = DataLoader(
        TestDataset(
            queries,
            sessions,
            args.nentity,
            args.nrelation,
        ),
        batch_size=args.test_batch_size,
        num_workers=args.cpu_num,
        collate_fn=TestDataset.collate_fn
    )
    evaluate(model, hard_answers, easy_answers, args, dataloader, query_name_dict, device, output_path, split, preference)


def main(args):
    if args.session_version == 3:
        if args.do_train:
            raise ValueError("session version 3 is evaluation-only; learned reranker training remains on v2")
        if args.preference_mode != "full":
            raise ValueError("session version 3 requires preference_mode: full")
        if (args.do_valid or args.do_test) and args.preference == "none":
            raise ValueError("session version 3 evaluation requires positive, negative, or mixed preference feedback")
        if args.reranker not in ("default", "score"):
            raise ValueError(
                "session version 3 supports only reranker: score or the default baseline"
            )
        if args.analyze_embeddings:
            raise ValueError("analyze_embeddings is not supported for session version 3")
        unsupported_tasks = set(args.tasks.split(".")) - {"2p", "3p"}
        if unsupported_tasks:
            raise ValueError(
                "session version 3 only supports 2p and 3p queries; "
                f"got {sorted(unsupported_tasks)}"
            )
    if args.preference_mode != "target" and args.reranker in ("ranknet", "nqr"):
        raise ValueError(f"{args.reranker} only supports target mode")
    if not 0.0 <= args.noise_fraction <= 1.0:
        raise ValueError("noise_fraction must be between 0 and 1")
    if args.analyze_embeddings and args.preference == "none":
        raise ValueError(
            "analyze_embeddings requires a preference type so reranking performance can be measured"
        )
    
    set_global_seed(args.seed)
    tasks = args.tasks.split('.')
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    with open('%s/stats.txt'%args.data_path) as f:
        stats = f.readlines()
        num_entities = int(stats[0].split(' ')[-1])
        num_relations = int(stats[1].split(' ')[-1])
    
    global id2ent, id2rel
    with open('%s/id2ent.pkl'%args.data_path, 'rb') as f:
        id2ent = pickle.load(f)
    with open('%s/ent2id.pkl'%args.data_path, 'rb') as f:
        ent2id = pickle.load(f)
    with open('%s/id2rel.pkl'%args.data_path, 'rb') as f:
        id2rel = pickle.load(f)

    args.nentity = num_entities
    args.nrelation = num_relations

    adj_list, edges_y, edges_p = read_triples([os.path.join(args.data_path, "train.txt")], args.nrelation, args.data_path)
    model = KGReasoning(args, device, adj_list, query_name_dict, name_answer_dict, args.preference_embedding, args.num_layers, args.activation, args.margin, args.wp, args.wn)

    if args.checkpoint:
        print(f"Loading checkpoint {args.checkpoint}")
        model.load_state_dict(torch.load(args.checkpoint))
        model.to(device)

    pprint(vars(args))

    dataset_name = args.data_path.split('/')[-1]
    folder_name = f"{dataset_name}_{args.fraction}_{args.thrshd}_{args.reranker}"
    if args.reranker == "cosine":
        folder_name += f"_{args.alpha_p}_{args.alpha_n}"
    elif args.reranker == "nqr":
        folder_name += f"_{args.lr}"
    if args.noise_fraction > 0:
        folder_name += f"_noise{args.noise_fraction}"
    if args.do_valid:
        folder_name += "_valid"
    if args.do_test:
        folder_name += "_test"
    folder_name += f"_v{args.session_version}_{args.preference}_{args.preference_mode}_{int(time.time())}"

    # Initialize wandb early to get run ID
    wandb.init(project="score", mode='online' if args.wandb else 'disabled', notes=args.notes)
    folder_name += f"_{wandb.run.id}"
    output_path = os.path.join('results', folder_name)
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # Now create wandb_config with valid output_path
    wandb_config = {**vars(args), "output_path": output_path}
    wandb.config.update(wandb_config)

    print(f"Running with output path {output_path}")

    if args.do_train:
        train(model, args, tasks, device, output_path)

    if args.do_valid:
        evaluate_split(args, tasks, "valid", model, query_name_dict, device, output_path, args.preference)

    if args.do_test:
        evaluate_split(args, tasks, "test", model, query_name_dict, device, output_path, args.preference)

    print(f"Done, output path is {output_path}")

if __name__ == '__main__':
    main(parse_args())
