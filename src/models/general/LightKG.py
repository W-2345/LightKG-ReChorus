# -*- coding: UTF-8 -*-

"""LightKG implemented for ReChorus 1.0.

Reference:
    YanHui Li et al. "LightKG: Efficient Knowledge-Aware Recommendations
    with Simplified GNN Architecture", KDD 2025.

The implementation keeps the three core ideas of LightKG:
    1. scalar relation encoding,
    2. linear sparse propagation with degree normalization,
    3. efficient contrastive regularization on the original graph.

ReChorus's KGReader stores item-item and item-attribute triples in
``corpus.relation_df``. User-item interactions are added as relation 0.
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


class LightKG(GeneralModel):
    reader = 'KGReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'cos_loss', 'beta_u', 'beta_i']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of user, entity and relation embeddings.')
        parser.add_argument('--n_layers', type=int, default=2,
                            help='Number of LightKG propagation layers.')
        parser.add_argument('--cos_loss', type=int, default=1,
                            help='Whether to use the LightKG contrastive loss.')
        parser.add_argument('--beta_u', type=float, default=1e-6,
                            help='Weight of the user contrastive loss.')
        parser.add_argument('--beta_i', type=float, default=1e-7,
                            help='Weight of the item contrastive loss.')
        parser.add_argument('--temperature', type=float, default=0.6,
                            help='Temperature of the contrastive loss.')
        parser.add_argument('--contrastive_batch', type=int, default=64,
                            help='Maximum number of nodes per side sampled '
                                 'for the contrastive loss (0 uses full batch).')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.cos_loss = args.cos_loss
        self.beta_u = args.beta_u
        self.beta_i = args.beta_i
        self.temperature = args.temperature
        self.contrastive_batch = args.contrastive_batch

        self.n_relations = corpus.n_relations
        self.entity_num = max(int(corpus.n_entities), self.item_num)
        self.node_num = self.user_num + self.entity_num
        self._cached_embeddings = None

        self._build_graph(corpus)
        self._define_params()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)

    def _define_params(self):
        self.user_embedding = nn.Embedding(self.user_num, self.emb_size)
        self.entity_embedding = nn.Embedding(self.entity_num, self.emb_size)
        # Relation 0 is user -> item. Relations 1..K are KG relations.
        # The second half stores the corresponding reverse relations.
        self.relation_embedding = nn.Embedding(2 * self.n_relations, 1)

    def _build_graph(self, corpus):
        train_df = corpus.data_df['train']
        inter_users = train_df['user_id'].to_numpy(dtype=np.int64)
        inter_items = train_df['item_id'].to_numpy(dtype=np.int64)

        relation_df = corpus.relation_df
        if len(relation_df) > 0:
            kg_src = relation_df['head'].to_numpy(dtype=np.int64)
            kg_rel = relation_df['relation'].to_numpy(dtype=np.int64)
            kg_dst = relation_df['tail'].to_numpy(dtype=np.int64)
        else:
            kg_src = np.empty(0, dtype=np.int64)
            kg_rel = np.empty(0, dtype=np.int64)
            kg_dst = np.empty(0, dtype=np.int64)

        # Full collaborative knowledge graph:
        #   users:            0 .. user_num-1
        #   items/entities:   user_num + entity_id
        inter_src = inter_users
        inter_dst = inter_items + self.user_num
        kg_src_shifted = kg_src + self.user_num
        kg_dst_shifted = kg_dst + self.user_num

        ckg_src = np.concatenate((
            inter_src,
            inter_dst,
            kg_src_shifted,
            kg_dst_shifted,
        ))
        ckg_dst = np.concatenate((
            inter_dst,
            inter_src,
            kg_dst_shifted,
            kg_src_shifted,
        ))
        ckg_rel = np.concatenate((
            np.zeros_like(inter_src),
            np.full_like(inter_src, self.n_relations),
            kg_rel,
            kg_rel + self.n_relations,
        ))

        # Degree normalization follows the LightKG paper:
        # d_src * d_dst with d = 1 / sqrt(total_degree).
        user_deg = np.bincount(inter_users, minlength=self.user_num).astype(np.float64)
        item_inter_deg = np.bincount(
            inter_items, minlength=self.item_num
        ).astype(np.float64)

        entity_deg = np.zeros(self.entity_num, dtype=np.float64)
        if len(kg_src) > 0:
            kg_edges = np.concatenate((
                np.stack((kg_src, kg_dst), axis=1),
                np.stack((kg_dst, kg_src), axis=1),
            ), axis=0)
            kg_edges = np.unique(kg_edges, axis=0)
            entity_deg = np.bincount(
                kg_edges[:, 0], minlength=self.entity_num
            ).astype(np.float64)
        entity_deg[:self.item_num] += item_inter_deg

        total_deg = np.concatenate((user_deg, entity_deg))
        inv_sqrt_deg = np.zeros_like(total_deg, dtype=np.float32)
        nonzero = total_deg > 0
        inv_sqrt_deg[nonzero] = np.power(total_deg[nonzero], -0.5).astype(
            np.float32
        )
        edge_degree_weight = (
            inv_sqrt_deg[ckg_src] * inv_sqrt_deg[ckg_dst]
        ).astype(np.float32)

        self.register_buffer(
            'ckg_edge_indices',
            torch.from_numpy(np.stack((ckg_src, ckg_dst), axis=0)).long(),
        )
        self.register_buffer(
            'ckg_relation_ids',
            torch.from_numpy(ckg_rel).long(),
        )
        self.register_buffer(
            'ckg_degree_weights',
            torch.from_numpy(edge_degree_weight).float(),
        )
        self.register_buffer(
            'node_degree',
            torch.from_numpy(inv_sqrt_deg).float(),
        )

        # Original graph used by the contrastive layer. Only user-item
        # interactions and item-item relations are retained, matching the
        # LightKG implementation's filter over original user/item nodes.
        ui_rows = np.concatenate((inter_users, inter_dst))
        ui_cols = np.concatenate((inter_dst, inter_users))
        item_item_mask = (kg_src < self.item_num) & (kg_dst < self.item_num)
        if np.any(item_item_mask):
            item_rows = kg_src[item_item_mask] + self.user_num
            item_cols = kg_dst[item_item_mask] + self.user_num
            ui_rows = np.concatenate((ui_rows, item_rows, item_cols))
            ui_cols = np.concatenate((ui_cols, item_cols, item_rows))

        self.ui_node_num = self.user_num + self.item_num
        ui_adj = sp.coo_matrix(
            (
                np.ones(len(ui_rows), dtype=np.float32),
                (ui_rows, ui_cols),
            ),
            shape=(self.ui_node_num, self.ui_node_num),
        ).tocsr()
        ui_adj.sum_duplicates()
        ui_adj.data[:] = 1.0
        ui_coo = ui_adj.tocoo()

        self.register_buffer(
            'ui_edge_indices',
            torch.from_numpy(
                np.stack((ui_coo.row, ui_coo.col), axis=0)
            ).long(),
        )
        self.register_buffer(
            'ui_edge_values',
            torch.ones(ui_coo.nnz, dtype=torch.float32),
        )

    def _get_all_embeddings(self):
        user_weight = self.user_embedding.weight
        entity_weight = self.entity_embedding.weight
        if self.training and self.dropout > 0:
            user_weight = F.dropout(
                user_weight, p=self.dropout, training=True
            )
            entity_weight = F.dropout(
                entity_weight, p=self.dropout, training=True
            )
        return torch.cat((user_weight, entity_weight), dim=0)

    def _propagate(self):
        all_embeddings = self._get_all_embeddings()
        layer_embeddings = [all_embeddings]

        relation_values = self.relation_embedding(
            self.ckg_relation_ids
        ).view(-1)
        adj_values = relation_values * self.ckg_degree_weights
        adj = torch.sparse_coo_tensor(
            self.ckg_edge_indices,
            adj_values,
            size=(self.node_num, self.node_num),
            device=all_embeddings.device,
            dtype=all_embeddings.dtype,
        ).coalesce()

        for _ in range(self.n_layers):
            all_embeddings = torch.sparse.mm(adj, all_embeddings)
            layer_embeddings.append(all_embeddings)

        final_embeddings = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        user_embeddings = final_embeddings[:self.user_num]
        entity_embeddings = final_embeddings[self.user_num:]
        return user_embeddings, entity_embeddings

    def forward(self, feed_dict):
        self.check_list = []
        if not self.training and self._cached_embeddings is not None:
            user_all, entity_all = self._cached_embeddings
        else:
            user_all, entity_all = self._propagate()
            if not self.training:
                self._cached_embeddings = (user_all, entity_all)

        users = feed_dict['user_id']
        items = feed_dict['item_id']
        user_vectors = user_all[users].unsqueeze(1)
        entity_vectors = entity_all[items]
        prediction = (user_vectors * entity_vectors).sum(dim=-1)

        out_dict = {'prediction': prediction}
        if self.training and self.cos_loss:
            out_dict['loss_user_id'] = feed_dict['user_id']
            out_dict['loss_pos_item_id'] = feed_dict['target_item_id']
            out_dict['loss_neg_item_id'] = feed_dict['negative_item_ids']
        return out_dict

    def _batch_similarity(self, row_ids, col_ids):
        """Return 1 - degree-weighted (A^2 + A) for the selected node pairs."""
        adj = torch.sparse_coo_tensor(
            self.ui_edge_indices,
            self.ui_edge_values,
            size=(self.ui_node_num, self.ui_node_num),
            device=row_ids.device,
            dtype=torch.float32,
        ).coalesce()

        row_count = row_ids.numel()
        col_count = col_ids.numel()
        row_pos = torch.arange(row_count, device=row_ids.device)
        col_pos = torch.arange(col_count, device=col_ids.device)

        # Sparse-dense matrix products avoid cuSPARSE SpGEMM, which is
        # unstable for large batches on some CUDA/PyTorch combinations.
        row_selector = torch.zeros(
            self.ui_node_num, row_count, device=row_ids.device
        )
        row_selector[row_ids, row_pos] = 1.0
        col_selector = torch.zeros(
            self.ui_node_num, col_count, device=col_ids.device
        )
        col_selector[col_ids, col_pos] = 1.0

        selected_rows = torch.sparse.mm(
            adj, row_selector
        ).transpose(0, 1)
        selected_cols = torch.sparse.mm(adj, col_selector)
        direct = selected_rows[:, col_ids]
        two_hop = selected_rows @ selected_cols

        row_deg = self.node_degree[row_ids]
        col_deg = self.node_degree[col_ids]
        degree_product = row_deg.unsqueeze(1) * col_deg.unsqueeze(0)
        return 1.0 - (direct + two_hop) * degree_product

    def _user_contrastive_loss(self, user_ids):
        embeddings = F.normalize(
            self.user_embedding(user_ids), p=2, dim=1
        )
        cosine = embeddings @ embeddings.transpose(0, 1)
        similarity = self._batch_similarity(user_ids, user_ids)
        degree = self.node_degree[user_ids]
        weight = 1.0 - degree.unsqueeze(1) * degree.unsqueeze(0)
        return torch.sum(
            weight * torch.exp(
                cosine * similarity / self.temperature
            )
        )

    def _item_contrastive_loss(self, pos_item_ids, neg_item_ids):
        pos_embeddings = F.normalize(
            self.entity_embedding(pos_item_ids), p=2, dim=1
        )
        neg_embeddings = F.normalize(
            self.entity_embedding(neg_item_ids), p=2, dim=1
        )
        cosine = pos_embeddings @ neg_embeddings.transpose(0, 1)

        pos_nodes = self.user_num + pos_item_ids
        neg_nodes = self.user_num + neg_item_ids
        similarity = self._batch_similarity(pos_nodes, neg_nodes)
        pos_degree = self.node_degree[pos_nodes]
        neg_degree = self.node_degree[neg_nodes]
        weight = 1.0 - pos_degree.unsqueeze(1) * neg_degree.unsqueeze(0)
        return torch.sum(
            weight * torch.exp(
                cosine * similarity / self.temperature
            )
        )

    def loss(self, out_dict):
        total_loss = super().loss(out_dict)
        if self.cos_loss:
            user_ids = out_dict['loss_user_id']
            pos_item_ids = out_dict['loss_pos_item_id']
            neg_item_ids = out_dict['loss_neg_item_id'][:, 0]
            batch_size = user_ids.numel()
            if self.contrastive_batch > 0:
                sample_size = min(batch_size, self.contrastive_batch)
            else:
                sample_size = batch_size

            if sample_size < batch_size:
                sample_idx = torch.randperm(
                    batch_size, device=user_ids.device
                )[:sample_size]
                user_ids = user_ids[sample_idx]
                pos_item_ids = pos_item_ids[sample_idx]
                neg_item_ids = neg_item_ids[sample_idx]
            scale = float(batch_size) ** 2 / float(sample_size) ** 2
            total_loss = (
                total_loss
                + scale
                * self.beta_u
                * self._user_contrastive_loss(user_ids)
                + scale
                * self.beta_i
                * self._item_contrastive_loss(pos_item_ids, neg_item_ids)
            )
        return total_loss

    def train(self, mode=True):
        if mode:
            self._cached_embeddings = None
        return super().train(mode)

    def load_model(self, model_path=None):
        super().load_model(model_path)
        self._cached_embeddings = None

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            user_id, target_item = (
                self.data['user_id'][index],
                self.data['item_id'][index],
            )
            if self.phase != 'train' and self.model.test_all:
                neg_items = np.arange(1, self.corpus.n_items)
            else:
                neg_items = self.data['neg_items'][index]
            item_ids = np.concatenate([[target_item], neg_items]).astype(int)
            feed_dict = {
                'user_id': user_id,
                'item_id': item_ids,
            }
            if self.phase == 'train':
                feed_dict['target_item_id'] = int(target_item)
                feed_dict['negative_item_ids'] = np.asarray(
                    neg_items, dtype=np.int64
                )
            return feed_dict
