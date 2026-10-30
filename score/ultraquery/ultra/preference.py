import collections
import logging
import os
import pickle
from collections import defaultdict

import scipy.stats as stats
import torch
from sklearn.metrics import ndcg_score
from torch.utils import data as torch_data
from tqdm import tqdm


logger = logging.getLogger(__name__)


def log_metrics(mode, metrics, file_pointer):
    for metric in metrics:
        logger.warning("%s %s: %f", mode, metric, metrics[metric])
        file_pointer.write("%s %s: %f\n" % (mode, metric, metrics[metric]))


def compute_metrics(scores, hard_answer, easy_answer):
    device = scores.device
    order = torch.argsort(scores, dim=-1, descending=True)
    ranking = torch.argsort(order)

    hard_answers = hard_answer.nonzero().flatten()
    easy_answers = easy_answer.nonzero().flatten()
    num_hard = len(hard_answers)
    num_easy = len(easy_answers)
    cur_ranking = ranking[torch.cat([easy_answers, hard_answers])]

    cur_ranking, indices = torch.sort(cur_ranking)
    masks_hard = indices >= num_easy
    masks_easy = indices < num_easy
    answer_list = torch.arange(num_hard + num_easy, dtype=torch.float, device=device)
    cur_ranking = cur_ranking.float() - answer_list + 1
    cur_ranking_hard = cur_ranking[masks_hard]
    cur_ranking_easy = cur_ranking[masks_easy]

    mrr_hard = torch.mean(1.0 / cur_ranking_hard).item()
    h1_hard = torch.mean((cur_ranking_hard <= 1).float()).item()
    h3_hard = torch.mean((cur_ranking_hard <= 3).float()).item()
    h10_hard = torch.mean((cur_ranking_hard <= 10).float()).item()
    if num_easy == 0:
        mrr_easy = h1_easy = h3_easy = h10_easy = 1.0
    else:
        mrr_easy = torch.mean(1.0 / cur_ranking_easy).item()
        h1_easy = torch.mean((cur_ranking_easy <= 1).float()).item()
        h3_easy = torch.mean((cur_ranking_easy <= 3).float()).item()
        h10_easy = torch.mean((cur_ranking_easy <= 10).float()).item()

    return {
        "mrr_hard": mrr_hard,
        "hits@1_hard": h1_hard,
        "hits@3_hard": h3_hard,
        "hits@10_hard": h10_hard,
        "num_hard_answer": num_hard,
        "mrr_easy": mrr_easy,
        "hits@1_easy": h1_easy,
        "hits@3_easy": h3_easy,
        "hits@10_easy": h10_easy,
        "num_easy_answer": num_easy,
    }


def compute_ndcg(relevance_scores, predicted_scores, k_values=(10, 100)):
    results = {}
    for k in k_values:
        results["ndcg@%d" % k] = ndcg_score(
            relevance_scores.unsqueeze(0).cpu(),
            predicted_scores.unsqueeze(0).cpu(),
            k=k,
            ignore_ties=False,
        )
    return results


def _subset_indices(split_set):
    if isinstance(split_set, torch_data.Subset):
        return list(split_set.indices), split_set.dataset
    return list(range(len(split_set))), split_set


def _feedback_sequence(preference, positives, negatives):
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
        raise ValueError("Unknown preference type `%s`" % preference)
    return session_feedback, session_labels


@torch.no_grad()
def evaluate_preferences(cfg, model, graph, split_set, mode, device):
    if cfg.preference_mode != "target" and cfg.reranker == "cosine":
        raise ValueError("cosine only supports target preference mode")

    was_training = model.training
    model.eval()

    indices, dataset = _subset_indices(split_set)
    if cfg.preference != "none":
        indices = [i for i in indices if len(dataset.sessions[i]) > 0]
    if cfg.test_run:
        indices = indices[:10]

    graph = graph.to(device) if device.type == "cuda" else graph
    evaluate_sessions = cfg.preference != "none"

    average_metrics = defaultdict(float)
    all_metrics = defaultdict(float)
    results = defaultdict(list)
    reranked_delta = defaultdict(lambda: defaultdict(list))
    total_metrics_over_10_steps = defaultdict(list)
    query_to_ranking = defaultdict(dict)

    with open("log.txt", "a", buffering=1) as progress_log:
        for index in tqdm(
            indices,
            desc="Evaluating on %s - preference: %s" % (mode, cfg.preference),
            mininterval=10,
            file=progress_log,
        ):
            item = dataset[index]
            meta = dataset.get_preference_item(index)

            query = item["query"].unsqueeze(0).to(device)
            easy_answer = item["easy_answer"].to(device)
            hard_answer = item["hard_answer"].to(device)
            query_type = dataset.id2type[item["type"]]
            sessions = meta["sessions"]

            scores = model.predict_probabilities(graph, query).squeeze(0)
            initial_metrics = compute_metrics(scores, hard_answer, easy_answer)

            if cfg.save_scores:
                query_to_ranking[query_type][meta["query_unflatten"]] = scores.detach().cpu().tolist()

            if evaluate_sessions:
                base_easy_answers = easy_answer.nonzero().flatten()

                for pos_id, variable_position_sessions in enumerate(sessions):
                    if cfg.preference_mode == "target" and pos_id < len(sessions) - 1:
                        continue
                    if len(variable_position_sessions) == 0:
                        continue

                    query_cumulative_metrics = defaultdict(float)
                    base_metrics = dict(initial_metrics)

                    for session in variable_position_sessions:
                        positives, negatives, pos_implicit_answers, neg_implicit_answers = session

                        relevance_scores = torch.zeros_like(scores, dtype=torch.long)
                        relevance_scores[neg_implicit_answers] = 1
                        relevance_scores[pos_implicit_answers] = 2

                        keep_mask = torch.ones_like(scores, dtype=torch.bool)
                        keep_mask[base_easy_answers] = False

                        rel_eval = relevance_scores[keep_mask]
                        scores_eval = scores[keep_mask]
                        base_metrics.update(compute_ndcg(rel_eval, scores_eval))

                        session_feedback, session_labels = _feedback_sequence(cfg.preference, positives, negatives)
                        if len(session_feedback) == 0:
                            continue

                        cumulative_metrics = defaultdict(float)
                        metrics_over_10_steps = defaultdict(list)

                        for t in range(len(session_feedback)):
                            preferences = torch.tensor(session_feedback[: t + 1], device=device, dtype=torch.long)
                            labels = torch.tensor(session_labels[: t + 1], device=device, dtype=torch.long)

                            if cfg.reranker == "default":
                                session_scores = scores
                            elif cfg.reranker == "cosine":
                                session_scores = model.rerank_cosine(graph, scores, preferences, labels)
                            elif cfg.reranker == "score":
                                if cfg.preference_mode == "full" and pos_id < len(sessions) - 1:
                                    session_scores = model.predict_probabilities(
                                        graph,
                                        query,
                                        preference=(preferences, labels),
                                        apply_at=pos_id,
                                        reranker="score",
                                    ).squeeze(0)
                                else:
                                    session_scores = model.rerank_score(graph, scores, preferences, labels)
                            else:
                                raise ValueError("Unknown reranker `%s`" % cfg.reranker)

                            pos_scores = session_scores[pos_implicit_answers].unsqueeze(1)
                            neg_scores = session_scores[neg_implicit_answers].unsqueeze(0)
                            pairwise_accuracy = (pos_scores > neg_scores).float().mean().item()
                            cumulative_metrics["pairwise_accuracy"] += pairwise_accuracy

                            instant_metrics = compute_metrics(session_scores, hard_answer, easy_answer)
                            instant_metrics.update(compute_ndcg(rel_eval, session_scores[keep_mask]))

                            for metric in instant_metrics:
                                if metric.startswith("num"):
                                    continue
                                absolute_delta = instant_metrics[metric] - base_metrics[metric]
                                relative_delta = absolute_delta / (1.0 if base_metrics[metric] == 0 else base_metrics[metric])
                                cumulative_metrics[metric] += instant_metrics[metric]
                                cumulative_metrics["%s_delta" % metric] += relative_delta
                                if t < 10 <= len(session_feedback):
                                    if t == 0:
                                        metrics_over_10_steps[metric].append(base_metrics[metric])
                                    metrics_over_10_steps[metric].append(instant_metrics[metric])
                                    metrics_over_10_steps["%s_delta" % metric].append(relative_delta)
                                if t == len(session_feedback) - 1:
                                    reranked_delta[query_type + "s%d" % pos_id][metric].append(absolute_delta)

                            if t < 10 <= len(session_feedback):
                                metrics_over_10_steps["pairwise_accuracy"].append(pairwise_accuracy)
                            if cfg.reranker == "default":
                                break

                        session_length = 1 if cfg.reranker == "default" else len(session_feedback)
                        for metric in cumulative_metrics:
                            query_cumulative_metrics[metric] += cumulative_metrics[metric] / session_length
                        for metric in metrics_over_10_steps:
                            total_metrics_over_10_steps[metric].append(metrics_over_10_steps[metric])

                    for metric, value in query_cumulative_metrics.items():
                        base_metrics["cumulative_%s" % metric] = value / len(variable_position_sessions)
                    results[query_type + "s%d" % pos_id].append(base_metrics)
            else:
                results[query_type].append(initial_metrics)

    metrics = collections.defaultdict(lambda: collections.defaultdict(int))
    for query_type in results:
        for metric in results[query_type][0].keys():
            if metric in ["num_hard_answer", "num_easy_answer"]:
                continue
            metrics[query_type][metric] = sum(result[metric] for result in results[query_type]) / len(results[query_type])
        metrics[query_type]["num_queries"] = len(results[query_type])

    if cfg.save_scores:
        for structure, rankings_dict in query_to_ranking.items():
            scores_output_path = os.path.join("query-scores", structure)
            os.makedirs(scores_output_path, exist_ok=True)
            with open(os.path.join(scores_output_path, "ultraquery_scores.pkl"), "wb") as fout:
                pickle.dump(rankings_dict, fout)

    num_query_structures = 0
    with open("all_metrics_%s_%s.txt" % (mode, cfg.preference), "w") as fout:
        for query_type in metrics:
            log_metrics("%s %s" % (mode, query_type), metrics[query_type], file_pointer=fout)
            for metric in metrics[query_type]:
                all_metrics["_".join([query_type, metric])] = metrics[query_type][metric]
                if metric != "num_queries":
                    average_metrics[metric] += metrics[query_type][metric]
            num_query_structures += 1

        for metric, value in average_metrics.items():
            average_metrics[metric] = value / num_query_structures
        log_metrics("%s average" % mode, average_metrics, file_pointer=fout)

        if reranked_delta:
            for query_type in reranked_delta:
                for metric in reranked_delta[query_type]:
                    query_delta = reranked_delta[query_type][metric]
                    average = sum(query_delta) / len(query_delta)
                    std = stats.sem(query_delta)
                    fout.write("%s average %s_delta: %f\n" % (query_type, metric, average))
                    fout.write("%s std %s_delta: %f\n" % (query_type, metric, std))
                    logger.warning("%s average %s_delta: %f", query_type, metric, average)
                    logger.warning("%s std %s_delta: %f", query_type, metric, std)

    with open("average_metrics_%s_%s.txt" % (mode, cfg.preference), "w") as fout:
        for metric in average_metrics:
            if num_query_structures > 0:
                average_metrics[metric] /= num_query_structures
            all_metrics["_".join(["average", metric])] = average_metrics[metric]
        log_metrics("%s average" % mode, average_metrics, file_pointer=fout)

    if evaluate_sessions:
        with open("p_values_%s_%s.txt" % (mode, cfg.preference), "w") as fout:
            for query_type in reranked_delta:
                p_values_dict = {}
                for metric, deltas in reranked_delta[query_type].items():
                    try:
                        _, p_value = stats.wilcoxon(deltas, alternative="two-sided")
                    except ValueError:
                        p_value = 1.0
                    p_values_dict[metric] = p_value
                log_metrics("%s delta p_value %s" % (mode, query_type), p_values_dict, file_pointer=fout)

        with open("metrics_over_time_%s_%s.pkl" % (mode, cfg.preference), "wb") as fout:
            pickle.dump(total_metrics_over_10_steps, fout)

    if was_training:
        model.train()

    return all_metrics
