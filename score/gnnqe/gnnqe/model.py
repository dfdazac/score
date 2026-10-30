import torch
import os
from torch import nn
from torch.nn import functional as F

from torchdrug import core, data, layers, utils
from torchdrug.layers import functional
from torchdrug.core import Registry as R

from score.qto.model import load_kbc

from .data import Stack


@R.register("model.GNN-QE")
class QueryExecutor(nn.Module, core.Configurable):
    """
    Query executor for answering multi-hop logical queries.

    Parameters:
        model (nn.Module): GNN model for node representation learning
        logic (str, optional): which fuzzy logic system to use, ``godel``, ``product`` or ``lukasiewicz``
        dropout_ratio (float, optional): ratio for traversal dropout
        num_mlp_layer (int, optional): number of MLP layers
    """

    stack_size = 2

    def __init__(self, model, logic="product", dropout_ratio=0.25, num_mlp_layer=2,
                 alpha=0.5, beta=0.0, wp=1.0, wn=1.0,
                 entity_representation_source="relation_concat", kbc_path=None):
        super(QueryExecutor, self).__init__()
        self.model = RelationProjection(model, num_mlp_layer)
        self.symbolic_model = SymbolicTraversal()
        self.logic = logic
        self.dropout_ratio = dropout_ratio
        self.alpha = alpha
        self.beta = beta
        self.wp = wp
        self.wn = wn
        self.entity_representation_source = entity_representation_source
        self.kbc_path = kbc_path
        self._entity_representation_cache = {}
        self._kbc_model = None

    def _get_kbc_model(self, graph):
        if self.entity_representation_source != "complex":
            return None
        if self.kbc_path is None:
            raise ValueError("`kbc_path` is required when `entity_representation_source` is `complex`")
        kbc_path = os.path.abspath(os.path.expanduser(self.kbc_path))
        if self._kbc_model is None:
            self._kbc_model = load_kbc(kbc_path, self.device, int(graph.num_node), int(graph.num_relation))
        entity_embedding = self._kbc_model.embeddings[0].weight
        if entity_embedding.shape[0] != int(graph.num_node):
            raise ValueError(
                "ComplEx checkpoint entity count (%d) does not match dataset entity count (%d)"
                % (entity_embedding.shape[0], int(graph.num_node))
            )
        return self._kbc_model

    def traversal_dropout(self, graph, h_prob, r_index):
        """Dropout edges that can be directly traversed to create an incomplete graph."""
        sample, h_index = h_prob.nonzero().t()
        r_index = r_index[sample]
        any = -torch.ones_like(h_index)
        pattern = torch.stack([h_index, any, r_index], dim=-1)
        inverse_pattern = torch.stack([any, h_index, r_index ^ 1], dim=-1)
        pattern = torch.cat([pattern, inverse_pattern])
        edge_index = graph.match(pattern)[0]

        # don't remove edges that break the graph into separate connected components
        h_index, t_index = graph.edge_list.t()[:2]
        degree_h = h_index.bincount()
        degree_t = t_index.bincount()
        h_index, t_index = graph.edge_list[edge_index, :2].t()
        must_keep = (degree_h[h_index] <= 1) | (degree_t[t_index] <= 1)
        edge_index = edge_index[~must_keep]

        is_sampled = torch.rand(len(edge_index), device=self.device) <= self.dropout_ratio
        edge_index = edge_index[is_sampled]

        edge_mask = ~functional.as_mask(edge_index, graph.num_edge)
        return graph.edge_mask(edge_mask)

    def execute(self, graph, query, all_loss=None, metric=None, preference=None, apply_at=None, reranker=None):
        """Execute queries on the graph."""
        # we use stacks to execute postfix notations
        # check out this tutorial if you are not familiar with the algorithm
        # https://www.andrew.cmu.edu/course/15-121/lectures/Stacks%20and%20Queues/Stacks%20and%20Queues.html
        batch_size = len(query)
        # we execute a neural model and a symbolic model at the same time
        # the symbolic model is used for traversal dropout at training time
        # the elements in a stack are fuzzy sets
        self.stack = Stack(batch_size, self.stack_size, graph.num_node, device=self.device)
        self.symbolic_stack = Stack(batch_size, self.stack_size, graph.num_node, device=self.device)
        self.var = Stack(batch_size, query.shape[1], graph.num_node, device=self.device)
        self.symbolic_var = Stack(batch_size, query.shape[1], graph.num_node, device=self.device)
        # instruction pointer
        self.IP = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        self.variable_position = 0
        all_sample = torch.ones(batch_size, dtype=torch.bool, device=self.device)
        op = query[all_sample, self.IP]

        while not op.is_stop().all():
            is_operand = op.is_operand()
            is_intersection = op.is_intersection()
            is_union = op.is_union()
            is_negation = op.is_negation()
            is_projection = op.is_projection()
            if is_operand.any():
                h_index = op[is_operand].get_operand()
                self.apply_operand(is_operand, h_index, graph.num_node)
            if is_intersection.any():
                self.apply_intersection(is_intersection, graph, preference=preference, apply_at=apply_at, reranker=reranker)
            if is_union.any():
                self.apply_union(is_union, graph, preference=preference, apply_at=apply_at, reranker=reranker)
            if is_negation.any():
                self.apply_negation(is_negation)
            # only execute projection when there are no other operations
            # since projection is the most expensive and we want to maximize the parallelism
            if not (is_operand | is_negation | is_intersection | is_union).any() and is_projection.any():
                r_index = op[is_projection].get_operand()
                self.apply_projection(is_projection, graph, r_index, all_loss=all_loss, metric=metric,
                                      preference=preference, apply_at=apply_at, reranker=reranker)
            op = query[all_sample, self.IP]

        if (self.stack.SP > 1).any():
            raise ValueError("More operands than expected")

    def forward(self, graph, query, all_loss=None, metric=None, preference=None, apply_at=None, reranker=None,
                return_prob=False):
        self.execute(graph, query, all_loss=all_loss, metric=metric,
                     preference=preference, apply_at=apply_at, reranker=reranker)

        # convert probability to logit for compatibility reasons
        t_prob = self.stack.pop()
        if return_prob:
            return t_prob
        t_logit = ((t_prob + 1e-10) / (1 - t_prob + 1e-10)).log()
        return t_logit

    def visualize(self, graph, full_graph, query):
        # get predictions and easy answers for each intermediate step
        self.execute(graph, query)
        var_probs = self.var.stack
        easy_answers = self.symbolic_var.stack

        # get all answers for each intermediate step
        self.execute(full_graph, query)
        all_answers = self.symbolic_var.stack

        return var_probs, easy_answers, all_answers

    def apply_operand(self, mask, h_index, num_node):
        h_prob = functional.one_hot(h_index, num_node)
        self.stack.push(mask, h_prob)
        self.symbolic_stack.push(mask, h_prob)
        self.var.push(mask, h_prob)
        self.symbolic_var.push(mask, h_prob)
        self.IP[mask] += 1

    def apply_intersection(self, mask, graph, preference=None, apply_at=None, reranker=None):
        y_prob, sym_y_prob = self.stack.pop(mask), self.symbolic_stack.pop(mask)
        x_prob, sym_x_prob = self.stack.pop(mask), self.symbolic_stack.pop(mask)
        z_prob = self.conjunction(x_prob, y_prob)
        sym_z_prob = self.conjunction(sym_x_prob, sym_y_prob)
        z_prob = self._maybe_apply_preference(z_prob, graph, preference, apply_at, reranker)
        self.stack.push(mask, z_prob)
        self.symbolic_stack.push(mask, sym_z_prob)
        self.var.push(mask, z_prob)
        self.symbolic_var.push(mask, sym_z_prob)
        self.variable_position += 1
        self.IP[mask] += 1

    def apply_union(self, mask, graph, preference=None, apply_at=None, reranker=None):
        y_prob, sym_y_prob = self.stack.pop(mask), self.symbolic_stack.pop(mask)
        x_prob, sym_x_prob = self.stack.pop(mask), self.symbolic_stack.pop(mask)
        z_prob = self.disjunction(x_prob, y_prob)
        sym_z_prob = self.disjunction(sym_x_prob, sym_y_prob)
        z_prob = self._maybe_apply_preference(z_prob, graph, preference, apply_at, reranker)
        self.stack.push(mask, z_prob)
        self.symbolic_stack.push(mask, sym_z_prob)
        self.var.push(mask, z_prob)
        self.symbolic_var.push(mask, sym_z_prob)
        self.variable_position += 1
        self.IP[mask] += 1

    def apply_negation(self, mask):
        x_prob, sym_x_prob = self.stack.pop(mask), self.symbolic_stack.pop(mask)
        y_prob = self.negation(x_prob)
        sym_y_prob = self.negation(sym_x_prob)
        self.stack.push(mask, y_prob)
        self.symbolic_stack.push(mask, sym_y_prob)
        self.var.push(mask, y_prob)
        self.symbolic_var.push(mask, sym_y_prob)
        self.IP[mask] += 1

    def apply_projection(self, mask, graph, r_index, all_loss=None, metric=None,
                         preference=None, apply_at=None, reranker=None):
        h_prob, sym_h_prob = self.stack.pop(mask), self.symbolic_stack.pop(mask)
        if all_loss is not None:
            # apply traversal dropout based on the output of the symbolic model
            graph = self.traversal_dropout(graph, sym_h_prob, r_index)

        # detach the variable to stabilize training
        h_prob = h_prob.detach()
        t_prob = self.model(graph, h_prob, r_index, all_loss=all_loss, metric=metric)
        sym_t_prob = self.symbolic_model(graph, sym_h_prob, r_index, all_loss=all_loss, metric=metric)
        t_prob = self._maybe_apply_preference(t_prob, graph, preference, apply_at, reranker)

        self.stack.push(mask, t_prob)
        self.symbolic_stack.push(mask, sym_t_prob)
        self.var.push(mask, t_prob)
        self.symbolic_var.push(mask, sym_t_prob)
        self.variable_position += 1
        self.IP[mask] += 1

    def count_variables(self, query):
        query = query.view(-1)
        count = 0
        for op in query:
            if op.is_stop():
                break
            if op.is_projection() or op.is_intersection() or op.is_union():
                count += 1
        return count

    def get_entity_representations(self, graph):
        if self.entity_representation_source == "complex":
            kbc_model = self._get_kbc_model(graph)
            entity_repr = kbc_model.embeddings[0].weight
            return F.normalize(entity_repr, dim=-1)

        cache_key = (int(graph.num_node), graph.edge_list.data_ptr(), self.model.query.weight.data_ptr())
        if cache_key in self._entity_representation_cache:
            return self._entity_representation_cache[cache_key]

        num_node = int(graph.num_node)
        rel_embedding = self.model.query.weight
        dim = rel_embedding.shape[-1]
        device = rel_embedding.device
        entity_repr = torch.zeros(num_node, dim * 2, device=device)

        edge_list = graph.edge_list[:, :3]
        h_index = edge_list[:, 0].long()
        t_index = edge_list[:, 1].long()
        r_index = edge_list[:, 2].long()
        rel_vec = rel_embedding[r_index]
        zeros = torch.zeros_like(rel_vec)

        entity_repr.index_add_(0, h_index, torch.cat([rel_vec, zeros], dim=-1))
        entity_repr.index_add_(0, t_index, torch.cat([zeros, rel_vec], dim=-1))
        entity_repr = F.normalize(entity_repr, dim=-1)
        self._entity_representation_cache[cache_key] = entity_repr
        return entity_repr

    def compute_similarities(self, graph, preferences, kind="real"):
        if self.entity_representation_source == "complex":
            kbc_model = self._get_kbc_model(graph)
            return kbc_model.compute_similarities(preferences, kind=kind)

        entity_repr = self.get_entity_representations(graph)
        pref_repr = entity_repr[preferences]
        pref_repr = F.normalize(pref_repr, dim=-1)
        similarities = pref_repr @ entity_repr.t()
        if kind == "abs":
            return similarities.abs()
        if kind == "real":
            return similarities
        raise ValueError("Unknown similarity kind `%s`" % kind)

    def rerank_cosine(self, graph, scores, preferences, labels, alpha=None, beta=None, mean=False):
        similarities = self.compute_similarities(graph, preferences, kind="abs")
        if alpha is None:
            alpha = self.alpha
        if beta is None:
            beta = self.beta

        if not mean:
            positive_similarities = similarities[labels == 1].sum(dim=0)
            negative_similarities = -similarities[labels == 0].sum(dim=0)
        else:
            positive_similarities = torch.zeros_like(scores)
            negative_similarities = torch.zeros_like(scores)
            pos_mask = labels == 1
            neg_mask = labels == 0
            if pos_mask.any():
                positive_similarities = similarities[pos_mask].mean(dim=0)
            if neg_mask.any():
                negative_similarities = -similarities[neg_mask].mean(dim=0)

        w_p = (1 + beta) / 2.0
        w_n = (1 - beta) / 2.0
        preference_scores = w_p * positive_similarities + w_n * negative_similarities
        return alpha * scores + (1.0 - alpha) * preference_scores

    def rerank_score(self, graph, scores, preferences, labels, eps=1e-6, wp=None, wn=None):
        similarities = self.compute_similarities(graph, preferences, kind="real")
        similarities = 0.5 * (similarities + 1.0)
        similarities = similarities.clamp(eps, 1.0 - eps)
        logits = torch.logit(scores.clamp(eps, 1.0 - eps))
        pos = similarities[labels == 1]
        neg = similarities[labels == 0]

        delta = torch.zeros_like(scores)
        if wp is None:
            wp = self.wp
        if wn is None:
            wn = self.wn
        if pos.numel():
            delta = delta + wp * torch.logit(pos).mean(dim=0)
        if neg.numel():
            delta = delta + wn * torch.logit(1.0 - neg).mean(dim=0)

        return torch.sigmoid(logits + delta)

    def _maybe_apply_preference(self, scores, graph, preference, apply_at, reranker):
        if reranker != "score" or preference is None or apply_at is None:
            return scores
        if self.variable_position != apply_at:
            return scores
        preferences, labels = preference
        if preferences.numel() == 0:
            return scores
        if scores.shape[0] != 1:
            raise ValueError("Preference-aware traversal currently expects batch size 1")
        reranked = self.rerank_score(graph, scores.squeeze(0), preferences, labels)
        return reranked.unsqueeze(0)

    def conjunction(self, x, y):
        if self.logic == "godel":
            return torch.min(x, y)
        elif self.logic == "product":
            return x * y
        elif self.logic == "lukasiewicz":
            return (x + y - 1).clamp(min=0)
        else:
            raise ValueError("Unknown fuzzy logic `%s`" % self.logic)

    def disjunction(self, x, y):
        if self.logic == "godel":
            return torch.max(x, y)
        elif self.logic == "product":
            return x + y - x * y
        elif self.logic == "lukasiewicz":
            return (x + y).clamp(max=1)
        else:
            raise ValueError("Unknown fuzzy logic `%s`" % self.logic)

    def negation(self, x):
        return 1 - x


@R.register("model.RelationProjection")
class RelationProjection(nn.Module, core.Configurable):
    """Wrap a GNN model for relation projection."""

    def __init__(self, model, num_mlp_layer=2):
        super(RelationProjection, self).__init__()
        self.model = model
        self.query = nn.Embedding(model.num_relation, model.input_dim)
        self.mlp = layers.MLP(model.output_dim, [model.output_dim] * (num_mlp_layer - 1) + [1])

    def forward(self, graph, h_prob, r_index, all_loss=None, metric=None):
        query = self.query(r_index)
        graph = graph.clone()
        with graph.graph():
            graph.query = query

        # initialize the input with the fuzzy set and query relation
        input = torch.einsum("bn, bd -> nbd", h_prob, query)
        # message passing
        output = self.model(graph, input, all_loss=all_loss, metric=metric)
        t_prob = torch.sigmoid(self.mlp(output["node_feature"]).squeeze(-1))

        return t_prob.t()


@R.register("model.Symbolic")
class SymbolicTraversal(nn.Module, core.Configurable):
    """Symbolic traversal algorithm."""

    def forward(self, graph, h_prob, r_index, all_loss=None, metric=None):
        batch_size = len(h_prob)
        any = -torch.ones_like(r_index)
        pattern = torch.stack([any, any, r_index], dim=-1)
        edge_index, num_edges = graph.match(pattern)
        num_nodes = graph.num_node.repeat(batch_size)
        graph = data.PackedGraph(
            graph.edge_list[edge_index],
            num_nodes=num_nodes,
            num_edges=num_edges,
            num_relation=graph.num_relation,
        )

        adjacency = utils.sparse_coo_tensor(graph.edge_list.t()[:2], graph.edge_weight,
                                            (graph.num_node, graph.num_node))
        t_prob = functional.generalized_spmm(adjacency.t(), h_prob.view(-1, 1), sum="max").clamp(min=0)

        return t_prob.view_as(h_prob)
