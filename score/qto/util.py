import csv
import numpy as np
import random
import torch
import time

from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def list2tuple(l):
    return tuple(list2tuple(x) if type(x)==list else x for x in l)

def tuple2list(t):
    return list(tuple2list(x) if type(x)==tuple else x for x in t)

flatten=lambda l: sum(map(flatten, l),[]) if isinstance(l,tuple) else [l]

def parse_time():
    return time.strftime("%Y.%m.%d-%H:%M:%S", time.localtime())

def set_global_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic=True

def eval_tuple(arg_return):
    """Evaluate a tuple string into a tuple."""
    if type(arg_return) == tuple:
        return arg_return
    if arg_return[0] not in ["(", "["]:
        arg_return = eval(arg_return)
    else:
        splitted = arg_return[1:-1].split(",")
        List = []
        for item in splitted:
            try:
                item = eval(item)
            except:
                pass
            if item == "":
                continue
            List.append(item)
        arg_return = tuple(List)
    return arg_return

def flatten_query(queries):
    all_queries = []
    for query_structure in queries:
        tmp_queries = list(queries[query_structure])
        all_queries.extend([(query, query_structure) for query in tmp_queries])
    return all_queries


class PreferenceEmbeddingAnalyzer:
    """Compare stored preference clusters with ComplEx entity embeddings.

    Each stored session is a partition of one variable's answer entities. We
    recreate an average-linkage cosine hierarchy in the ComplEx space and find
    the smallest node containing all positive entities. Analysis uses the full
    stored session, corresponding to the final (largest) preference set rather
    than every incremental interaction step.
    """

    fieldnames = (
        "query_type",
        "precision",
        "query",
        "variable_position",
        "session_index",
        "positive_size",
        "negative_size",
        "answer_set_size",
        "cluster_size",
        "false_positive_size",
        "feedback_size",
        "pairwise_accuracy",
        "mrr_hard",
        "hits@1_hard",
        "hits@3_hard",
        "hits@10_hard",
        "num_hard_answer",
        "mrr_easy",
        "hits@1_easy",
        "hits@3_easy",
        "hits@10_easy",
        "num_easy_answer",
        "ndcg@10",
        "ndcg@100",
    )

    def __init__(self, entity_embeddings):
        self.entity_embeddings = entity_embeddings
        self.rows = []

    @staticmethod
    def _complex_cosine_distances(embeddings):
        """Return condensed real-Hermitian cosine distances.

        ComplEx stores the real and imaginary coordinates concatenated. The
        real part of its normalized Hermitian product is the similarity used by
        SCORE (``compute_similarities(kind="real")``), and is also equal to
        ordinary cosine similarity on those concatenated coordinates.
        """
        if embeddings.shape[1] % 2:
            raise ValueError("ComplEx embeddings must contain real/imaginary halves")

        real, imaginary = np.split(embeddings, 2, axis=1)
        complex_embeddings = real + 1j * imaginary
        norms = np.linalg.norm(complex_embeddings, axis=1)
        if np.any(norms == 0):
            raise ValueError("Cannot compute cosine distance for a zero ComplEx embedding")

        similarities = np.real(
            complex_embeddings @ complex_embeddings.conj().T
        ) / np.outer(norms, norms)
        distances = np.clip(1.0 - similarities, 0.0, 2.0)
        np.fill_diagonal(distances, 0.0)
        return squareform(distances, checks=False)

    @staticmethod
    def _smallest_positive_cluster(linkage_matrix, positive_size):
        """Return the smallest hierarchy node containing every positive leaf."""
        num_leaves = linkage_matrix.shape[0] + 1
        clusters = {i: {i} for i in range(num_leaves)}
        positive_leaves = set(range(positive_size))
        smallest_cluster = None

        for i, merge in enumerate(linkage_matrix):
            left, right = int(merge[0]), int(merge[1])
            cluster = clusters[left] | clusters[right]
            clusters[num_leaves + i] = cluster
            if positive_leaves.issubset(cluster):
                smallest_cluster = cluster
                break

        if smallest_cluster is None:
            raise RuntimeError("Could not find a hierarchy node containing all positives")
        return smallest_cluster

    def analyze_session(self, query_type, query, variable_position,
                        session_index, positives, negatives):
        """Analyze one full positive/negative partition and retain a CSV row."""
        positives = sorted(set(positives))
        negatives = sorted(set(negatives))
        overlap = set(positives) & set(negatives)
        if overlap:
            raise ValueError(
                f"Positive and negative preference sets overlap for {len(overlap)} entities"
            )
        if not positives:
            raise ValueError("Cannot analyze a preference session without positives")
        if not negatives:
            raise ValueError("Cannot analyze a preference session without negatives")

        entity_ids = positives + negatives
        session_embeddings = self.entity_embeddings[entity_ids]
        if torch.is_tensor(session_embeddings):
            session_embeddings = session_embeddings.detach().cpu().numpy()
        else:
            session_embeddings = np.asarray(session_embeddings)

        distances = self._complex_cosine_distances(session_embeddings)
        hierarchy = linkage(distances, method="average")
        cluster = self._smallest_positive_cluster(hierarchy, len(positives))
        cluster_size = len(cluster)

        row = {
            "query_type": query_type,
            # All positives are in the smallest containing cluster, so this is
            # the fraction of that cluster that is positive.
            "precision": len(positives) / cluster_size,
            "query": repr(query),
            "variable_position": variable_position,
            "session_index": session_index,
            "positive_size": len(positives),
            "negative_size": len(negatives),
            "answer_set_size": len(entity_ids),
            "cluster_size": cluster_size,
            "false_positive_size": cluster_size - len(positives),
        }
        self.rows.append(row)
        return row

    @staticmethod
    def add_performance(row, feedback_size, pairwise_accuracy, metrics):
        """Attach reranking performance at the final interaction step."""
        row["feedback_size"] = feedback_size
        row["pairwise_accuracy"] = pairwise_accuracy
        row.update(metrics)

    def write_csv(self, path):
        """Write all retained per-session measurements to ``path``."""
        with open(path, "w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
