from __future__ import absolute_import, division, print_function, unicode_literals
import json
import logging
import math
import os
import sys
from io import open
import json
import logging
import math
import os
import sys
from io import open
import torch
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss, BCELoss
from pytorch_transformers import BertConfig
from pytorch_transformers.modeling_utils import PreTrainedModel, prune_linear_layer
from pytorch_transformers import BERT_PRETRAINED_MODEL_ARCHIVE_MAP
logger = logging.getLogger(__name__)
def load_tf_weights_in_bert(model, config, tf_checkpoint_path):
    """ Load tf checkpoints in a pytorch model. """
    try:
        import re
        import numpy as np
        import tensorflow as tf
    except ImportError:
        raise
    tf_path = os.path.abspath(tf_checkpoint_path)
    logger.info("Converting TensorFlow checkpoint from {}".format(tf_path))
    init_vars = tf.train.list_variables(tf_path)
    names, arrays = [], []
    for name, shape in init_vars:
        logger.info("Loading TF weight {} with shape {}".format(name, shape))
        array = tf.train.load_variable(tf_path, name)
        names.append(name); arrays.append(array)
    for name, array in zip(names, arrays):
        name = name.split('/')
        if any(n in ["adam_v", "adam_m", "global_step"] for n in name):
            logger.info("Skipping {}".format("/".join(name)))
            continue
        pointer = model
        for m_name in name:
            if re.fullmatch(r'[A-Za-z]+_\d+', m_name):
                l = re.split(r'_(\d+)', m_name)
            else:
                l = [m_name]
            if l[0] == 'kernel' or l[0] == 'gamma':
                pointer = getattr(pointer, 'weight')
            elif l[0] == 'output_bias' or l[0] == 'beta':
                pointer = getattr(pointer, 'bias')
            elif l[0] == 'output_weights':
                pointer = getattr(pointer, 'weight')
            elif l[0] == 'squad':
                pointer = getattr(pointer, 'classifier')
            else:
                try:
                    pointer = getattr(pointer, l[0])
                except AttributeError:
                    logger.info("Skipping {}".format("/".join(name)))
                    continue
            if len(l) >= 2:
                num = int(l[1])
                pointer = pointer[num]
        if m_name[-11:] == '_embeddings':
            pointer = getattr(pointer, 'weight')
        elif m_name == 'kernel':
            array = np.transpose(array)
        try:
            assert pointer.shape == array.shape
        except AssertionError as e:
            e.args += (pointer.shape, array.shape)
            raise
        logger.info("Initialize PyTorch weight {}".format(name))
        pointer.data = torch.from_numpy(array)
    return model
def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
def swish(x):
    return x * torch.sigmoid(x)
ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu, "swish": swish}
try:
    from apex.normalization.fused_layer_norm import FusedLayerNorm as BertLayerNorm
except (ImportError, AttributeError) as e:
    BertLayerNorm = torch.nn.LayerNorm
class BertEmbeddings(nn.Module):
    """Construct the embeddings from word, position, token_type, POS, word-level and sentence-level sentiment embeddings."""
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(BertEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        if senti_embedding:
            self.senti_embeddings = nn.Embedding(3, config.hidden_size, padding_idx=2)
        else:
            self.register_parameter('senti_embeddings', None)
        if pos_tag_embedding:
            self.pos_tag_embeddings = nn.Embedding(5, config.hidden_size, padding_idx=4)
        else:
            self.register_parameter('pos_tag_embeddings', None)
        if polarity_embedding:
            self.polarity_embeddings = nn.Embedding(6, config.hidden_size, padding_idx=5)
        else:
            self.register_parameter('polarity_embeddings', None)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    def forward(self, input_ids, token_type_ids=None, position_ids=None, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None):
        seq_length = input_ids.size(1)
        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        if senti_word_ids is not None and self.senti_embeddings is not None:
            senti_word_embeddings = self.senti_embeddings(senti_word_ids)
        else:
            senti_word_embeddings = 0
        if pos_tag_ids is not None and self.pos_tag_embeddings is not None:
            pos_tag_embeddings = self.pos_tag_embeddings(pos_tag_ids)
        else:
            pos_tag_embeddings = 0
        if polarity_ids is not None and self.polarity_embeddings is not None:
            polarity_embeddings = self.polarity_embeddings(polarity_ids)
        else:
            polarity_embeddings = 0
        words_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = words_embeddings + position_embeddings + token_type_embeddings + senti_word_embeddings + pos_tag_embeddings + polarity_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings
class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super(BertSelfAttention, self).__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden size (%d) not multiple of heads (%d)" % (config.hidden_size, config.num_attention_heads))
        self.output_attentions = config.output_attentions
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key   = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    def forward(self, hidden_states, attention_mask, head_mask=None):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer   = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer   = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)
        if head_mask is not None:
            attention_probs = attention_probs * head_mask
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        outputs = (context_layer, attention_probs) if self.output_attentions else (context_layer,)
        return outputs
class BertSelfOutput(nn.Module):
    def __init__(self, config):
        super(BertSelfOutput, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states
class BertAttention(nn.Module):
    def __init__(self, config):
        super(BertAttention, self).__init__()
        self.self = BertSelfAttention(config)
        self.output = BertSelfOutput(config)
        self.pruned_heads = set()
    def prune_heads(self, heads):
        if len(heads) == 0:
            return
        mask = torch.ones(self.self.num_attention_heads, self.self.attention_head_size)
        heads = set(heads) - self.pruned_heads
        for head in heads:
            head = head - sum(1 if h < head else 0 for h in self.pruned_heads)
            mask[head] = 0
        mask = mask.view(-1).contiguous().eq(1)
        index = torch.arange(len(mask))[mask].long()
        self.self.query = prune_linear_layer(self.self.query, index)
        self.self.key   = prune_linear_layer(self.self.key, index)
        self.self.value = prune_linear_layer(self.self.value, index)
        self.output.dense = prune_linear_layer(self.output.dense, index, dim=1)
        self.self.num_attention_heads = self.self.num_attention_heads - len(heads)
        self.self.all_head_size = self.self.attention_head_size * self.self.num_attention_heads
        self.pruned_heads = self.pruned_heads.union(heads)
    def forward(self, input_tensor, attention_mask, head_mask=None):
        self_outputs = self.self(input_tensor, attention_mask, head_mask)
        attention_output = self.output(self_outputs[0], input_tensor)
        outputs = (attention_output,) + self_outputs[1:]
        return outputs
class BertIntermediate(nn.Module):
    def __init__(self, config):
        super(BertIntermediate, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str) or (sys.version_info[0] == 2 and isinstance(config.hidden_act, unicode)):
            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act
    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states
class BertOutput(nn.Module):
    def __init__(self, config):
        super(BertOutput, self).__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states
class BertLayer(nn.Module):
    def __init__(self, config):
        super(BertLayer, self).__init__()
        self.attention   = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output      = BertOutput(config)
    def forward(self, hidden_states, attention_mask, head_mask=None):
        attention_outputs = self.attention(hidden_states, attention_mask, head_mask)
        attention_output  = attention_outputs[0]
        intermediate_output = self.intermediate(attention_output)
        layer_output      = self.output(intermediate_output, attention_output)
        outputs = (layer_output,) + attention_outputs[1:]
        return outputs
class BertEncoder(nn.Module):
    def __init__(self, config):
        super(BertEncoder, self).__init__()
        self.output_attentions = config.output_attentions
        self.output_hidden_states = config.output_hidden_states
        self.layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])
    def forward(self, hidden_states, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None,
                attention_mask=None, head_mask=None):
        all_hidden_states = ()
        all_attentions = ()
        for i, layer_module in enumerate(self.layer):
            if self.output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            layer_outputs = layer_module(hidden_states, attention_mask, head_mask[i])
            hidden_states = layer_outputs[0]
            if self.output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)
        if self.output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        outputs = (hidden_states,)
        if self.output_hidden_states:
            outputs = outputs + (all_hidden_states,)
        if self.output_attentions:
            outputs = outputs + (all_attentions,)
        return outputs
class BertPooler(nn.Module):
    def __init__(self, config):
        super(BertPooler, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()
    def forward(self, hidden_states):
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output
class BertPredictionHeadTransform(nn.Module):
    def __init__(self, config):
        super(BertPredictionHeadTransform, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        if isinstance(config.hidden_act, str) or (sys.version_info[0] == 2 and isinstance(config.hidden_act, unicode)):
            self.transform_act_fn = ACT2FN[config.hidden_act]
        else:
            self.transform_act_fn = config.hidden_act
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        return hidden_states
class BertLMPredictionHead(nn.Module):
    def __init__(self, config):
        super(BertLMPredictionHead, self).__init__()
        self.transform = BertPredictionHeadTransform(config)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))
    def forward(self, hidden_states):
        hidden_states = self.transform(hidden_states)
        hidden_states = self.decoder(hidden_states) + self.bias
        return hidden_states
class BertPreTrainingHeads(nn.Module):
    def __init__(self, config):
        super(BertPreTrainingHeads, self).__init__()
        self.predictions = BertLMPredictionHead(config)
        self.seq_relationship = nn.Linear(config.hidden_size, 2)
    def forward(self, sequence_output, pooled_output):
        prediction_scores = self.predictions(sequence_output)
        seq_relationship_score = self.seq_relationship(pooled_output)
        return prediction_scores, seq_relationship_score
class BertPreTrainedModel(PreTrainedModel):
    config_class = BertConfig
    pretrained_model_archive_map = BERT_PRETRAINED_MODEL_ARCHIVE_MAP
    load_tf_weights = load_tf_weights_in_bert
    base_model_prefix = "bert"
    def _init_weights(self, module):
        init_range = getattr(self.config, "initializer_range", 0.02)
        if isinstance(module, (nn.Linear, nn.Embedding)):
            weight = getattr(module, "weight", None)
            if hasattr(weight, "data"):
                weight.data.normal_(mean=0.0, std=init_range)
        elif isinstance(module, BertLayerNorm):
            bias = getattr(module, "bias", None)
            weight = getattr(module, "weight", None)
            if hasattr(bias, "data"):
                bias.data.zero_()
            if hasattr(weight, "data"):
                weight.data.fill_(1.0)
        bias = getattr(module, "bias", None)
        if isinstance(module, nn.Linear) and hasattr(bias, "data"):
            bias.data.zero_()
class BertModel(BertPreTrainedModel):
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(BertModel, self).__init__(config)
        self.embeddings = BertEmbeddings(config,
                                         pos_tag_embedding=pos_tag_embedding,
                                         senti_embedding=senti_embedding,
                                         polarity_embedding=polarity_embedding)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        self.init_weights()
    def _resize_token_embeddings(self, new_num_tokens):
        old_embeddings = self.embeddings.word_embeddings
        new_embeddings = self._get_resized_embeddings(old_embeddings, new_num_tokens)
        self.embeddings.word_embeddings = new_embeddings
        return self.embeddings.word_embeddings
    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)
    def forward(self, input_ids, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None,
                pos_ids=None, senti_word_ids=None, polarity_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        if head_mask is not None:
            if head_mask.dim() == 1:
                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.expand(self.config.num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.to(dtype=next(self.parameters()).dtype)
        else:
            head_mask = [None] * self.config.num_hidden_layers
        embedding_output = self.embeddings(
            input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            pos_tag_ids=pos_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )
        encoder_outputs = self.encoder(
            embedding_output, visual, acoustic, visual_ids, acoustic_ids,
            attention_mask=extended_attention_mask, head_mask=head_mask
        )
        sequence_output = encoder_outputs[0]
        pooled_output   = self.pooler(sequence_output)
        outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]
        return outputs
class BertForSequenceClassification(BertPreTrainedModel):
    config_class = BertConfig
    pretrained_model_archive_map = BERT_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "bert"
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)
        from importlib import import_module
        RobertaMod = import_module('.modeling_sentilr_roberta', package=__package__)
        SCEFPredictionHead = getattr(RobertaMod, 'SCEFPredictionHead')
        self.classifier = SCEFPredictionHead(config)
        self.init_weights()
    def forward(self, input_ids, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None, pos_tag_ids=None,
                senti_word_ids=None, polarity_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, labels=None):
        outputs = self.bert(
            input_ids,
            visual=visual, acoustic=acoustic,
            visual_ids=visual_ids, acoustic_ids=acoustic_ids,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids, polarity_ids=polarity_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, head_mask=head_mask,
        )
        sequence_output = outputs[0]
        logits = self.classifier(
            sequence_output,
            visual=visual, visual_ids=visual_ids,
            acoustic=acoustic, acoustic_ids=acoustic_ids,
            attention_mask=attention_mask
        )
        total_loss = None
        if labels is not None:
            if self.num_labels == 1:
                total_loss = MSELoss()(logits.view(-1), labels.view(-1))
            else:
                total_loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))
        sp = getattr(self.classifier, 'last_sp_losses', {"align": torch.tensor(0.0), "orth": torch.tensor(0.0), "privsep": torch.tensor(0.0), "adv": torch.tensor(0.0)})
        sp_align_w   = float(getattr(self.classifier, "sp_align_w",   0.1))
        sp_orth_w    = float(getattr(self.classifier, "sp_orth_w",    0.1))
        sp_privsep_w = float(getattr(self.classifier, "sp_privsep_w", 0.05))
        sp_adv_w     = float(getattr(self.classifier, "sp_adv_w",     0.05))
        use_adv      = bool(getattr(self.classifier, "use_sp_adv", False))
        reg = sp_align_w * sp["align"] + sp_orth_w * sp["orth"] + sp_privsep_w * sp["privsep"] + (sp_adv_w * sp["adv"] if use_adv else 0.0)
        if total_loss is None:
            return (logits,) + outputs[2:]
        else:
            return (total_loss + reg, logits) + outputs[2:]
class BertForMultilabelClassification(BertPreTrainedModel):
    """
    多标签也复用 roberta 的融合头，然后接 Sigmoid；同样叠加 SP 正则。
    """
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)
        from importlib import import_module
        RobertaMod = import_module('.modeling_sentilr_roberta', package=__package__)
        SCEFPredictionHead = getattr(RobertaMod, 'SCEFPredictionHead')
        self.classifier = SCEFPredictionHead(config)
        self.sigmoid = nn.Sigmoid()
        self.init_weights()
    def forward(self, input_ids, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None,
                visual=None, acoustic=None, visual_ids=None, acoustic_ids=None, labels=None):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, head_mask=head_mask,
            pos_ids=pos_tag_ids, senti_word_ids=senti_word_ids, polarity_ids=polarity_ids,
            visual=visual, acoustic=acoustic, visual_ids=visual_ids, acoustic_ids=acoustic_ids
        )
        sequence_output = outputs[0]
        logits = self.classifier(
            sequence_output,
            visual=visual, visual_ids=visual_ids,
            acoustic=acoustic, acoustic_ids=acoustic_ids,
            attention_mask=attention_mask
        )
        logits = self.sigmoid(logits)
        total_loss = None
        if labels is not None:
            if self.num_labels == 1:
                total_loss = MSELoss()(logits.view(-1), labels.view(-1))
            else:
                total_loss = BCELoss()(logits.view(-1), labels.view(-1))
        sp = getattr(self.classifier, 'last_sp_losses', {"align": torch.tensor(0.0), "orth": torch.tensor(0.0), "privsep": torch.tensor(0.0), "adv": torch.tensor(0.0)})
        sp_align_w   = float(getattr(self.classifier, "sp_align_w",   0.1))
        sp_orth_w    = float(getattr(self.classifier, "sp_orth_w",    0.1))
        sp_privsep_w = float(getattr(self.classifier, "sp_privsep_w", 0.05))
        sp_adv_w     = float(getattr(self.classifier, "sp_adv_w",     0.05))
        use_adv      = bool(getattr(self.classifier, "use_sp_adv", False))
        reg = sp_align_w * sp["align"] + sp_orth_w * sp["orth"] + sp_privsep_w * sp["privsep"] + (sp_adv_w * sp["adv"] if use_adv else 0.0)
        if total_loss is None:
            return (logits,) + outputs[2:]
        else:
            return (total_loss + reg, logits) + outputs[2:]
class BertForMultipleChoice(BertPreTrainedModel):
    """
    Multiple-Choice 任务不引入 A/V 融合头，保持标准做法（与 roberta MC 实现一致的头部：CLS->Dropout->Linear）。
    """
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super().__init__(config)
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.init_weights()
    def forward(self, input_ids, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None,
                token_type_ids=None, attention_mask=None, labels=None,
                position_ids=None, head_mask=None):
        num_choices = input_ids.shape[1]
        flat_input_ids   = input_ids.view(-1, input_ids.size(-1))
        flat_pos_ids     = pos_tag_ids.view(-1, pos_tag_ids.size(-1)) if pos_tag_ids is not None else None
        flat_senti_ids   = senti_word_ids.view(-1, senti_word_ids.size(-1)) if senti_word_ids is not None else None
        flat_polarity_ids= polarity_ids.view(-1, polarity_ids.size(-1)) if polarity_ids is not None else None
        flat_position_ids= position_ids.view(-1, position_ids.size(-1)) if position_ids is not None else None
        flat_token_types = token_type_ids.view(-1, token_type_ids.size(-1)) if token_type_ids is not None else None
        flat_attn_mask   = attention_mask.view(-1, attention_mask.size(-1)) if attention_mask is not None else None
        outputs = self.bert(
            flat_input_ids,
            position_ids=flat_position_ids,
            token_type_ids=flat_token_types,
            attention_mask=flat_attn_mask,
            head_mask=head_mask,
            pos_ids=flat_pos_ids,
            senti_word_ids=flat_senti_ids,
            polarity_ids=flat_polarity_ids
        )
        pooled_output = outputs[1]
        logits = self.classifier(self.dropout(pooled_output))
        reshaped_logits = logits.view(-1, num_choices)
        out = (reshaped_logits,) + outputs[2:]
        if labels is not None:
            loss = CrossEntropyLoss()(reshaped_logits, labels)
            out = (loss,) + out
        return out
class BertForTokenClassification(BertPreTrainedModel):
    """逐 token 任务保持标准做法：不引入 A/V 融合，避免维度不匹配。"""
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config,
                              pos_tag_embedding=pos_tag_embedding,
                              senti_embedding=senti_embedding,
                              polarity_embedding=polarity_embedding)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.init_weights()
    def forward(self, input_ids, pos_tag_ids=None, senti_word_ids=None, polarity_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None, labels=None):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        out = (logits,) + outputs[2:]
        if labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-1)
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, self.num_labels)[active_loss]
                active_labels = labels.view(-1)[active_loss]
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            out = (loss,) + out
        return out
