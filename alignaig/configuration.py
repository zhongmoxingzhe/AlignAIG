from transformers.configuration_utils import PretrainedConfig


class AlignAIGConfig(PretrainedConfig):
    model_type = "alignaig"

    def __init__(
        self,
        hidden_size: int = 64,
        cross_hidden_size: int = 3584,
        cross_num_heads: int = 8,
        num_classes: int = 4,
        num_graph_layers: int = 3,
        num_cross_decoder_layers: int = 2,
        sae_lambda: float = 0.095,
        attn_floor: float = 0.1,
        degree_threshold: int = 4,
        degree_loss_weight: float = 0.1,
        rank_loss_weight: float = 0.3,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.cross_hidden_size = cross_hidden_size
        self.cross_num_heads = cross_num_heads
        self.num_classes = num_classes
        self.num_graph_layers = num_graph_layers
        self.num_cross_decoder_layers = num_cross_decoder_layers
        self.sae_lambda = sae_lambda
        self.attn_floor = attn_floor
        self.degree_threshold = degree_threshold
        self.degree_loss_weight = degree_loss_weight
        self.rank_loss_weight = rank_loss_weight
        self.dropout = dropout
