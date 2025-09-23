import torch
import torch.nn as nn
import math


class LayerNormalization(nn.Module):
    """
    Implements Layer Normalization for stabilizing and accelerating training.

    Why it is used:
    - Normalizes each input token's feature vector to have mean 0 and standard deviation 1.
    - Helps stabilize gradients and speeds up training, especially in deep models like Transformers.
    - Reduces internal covariate shift by maintaining consistent input distributions across layers.

    Goal:
    - For each token's vector, compute:
        mean = average of the features
        std = standard deviation of the features
        normalized_x = (x - mean) / (std + epsilon)
    - Then apply learnable scaling (alpha) and shifting (bias):
        output = alpha * normalized_x + bias

    Parameters:
    - epsilon: Small constant to avoid division by zero.
    - alpha: Learnable scale parameter (initialized as 1).
    - bias: Learnable shift parameter (initialized as 0).

    Example:
    ----------
    Given x = [2.0, 4.0, 6.0, 8.0],
    mean = 5.0,
    std = 2.236,
    normalized_x = [(2-5)/2.236, (4-5)/2.236, (6-5)/2.236, (8-5)/2.236]
                 = [-1.341, -0.447, 0.447, 1.341]
    If alpha = 1, bias = 0,
    output = normalized_x.

    Typical usage:
    - Applied before or after Multi-Head Attention and FeedForward blocks in Transformer layers.
    """

    def __init__(self, epsilon: float = 10**-6) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.alpha = nn.Parameter(torch.ones(1))  # Multiplicative scale parameter
        self.bias = nn.Parameter(torch.zeros(1))  # Additive bias parameter

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.epsilon) + self.bias


class InputEmbedding(nn.Module):
    """
    Implements input token embeddings for the Transformer architecture.

    Why it is used:
    - Converts input token indices (integers) into dense, learnable vector representations.
    - Allows the model to map discrete tokens into a continuous space where semantic relationships can be captured.
    - Essential as Transformers cannot work directly on raw token IDs.

    Goal:
    - Given token indices x of shape (batch, seq_len), map each token to a vector of size d_model using nn.Embedding.
    - Scale the embeddings by sqrt(d_model) as described in "Attention is All You Need" to maintain consistent variance.

    Formula:
        embedding_output = embedding(x) * sqrt(d_model)

    Parameters:
    - d_model: The dimension of the embedding vectors and hidden states used in the Transformer.
    - vocab_size: The number of unique tokens in the vocabulary.

    Example:
    ----------
    Suppose:
        vocab_size = 10000,
        d_model = 512,
    and input:
        x = [5, 9, 2]
    nn.Embedding will convert:
        5 -> [0.1, 0.3, ..., 0.05]  # length 512
        9 -> [0.04, 0.2, ..., -0.1] # length 512
        2 -> [-0.2, 0.07, ..., 0.3] # length 512
    These vectors are then scaled by sqrt(512) ≈ 22.63 for stable initialization and consistent variance.

    Typical usage:
    - Used at the very beginning of a Transformer model pipeline to transform input tokens into embeddings
      before adding positional encodings and passing into the encoder stack.
    """

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    Implements positional encoding for the Transformer architecture.

    Why it is used:
    - Transformers have no recurrence or convolution, so they lack awareness of token order.
    - Positional Encoding injects position information into input embeddings, enabling the model to utilize order while maintaining full parallelization.
    - Uses fixed sinusoidal functions to encode positions, allowing the model to generalize to longer sequences.

    Goal:
    - For each position pos (0 to seq_len-1) and each dimension i (0 to d_model-1):
        if i is even:
            PE[pos, i] = sin(pos / (10000^(i / d_model)))
        if i is odd:
            PE[pos, i] = cos(pos / (10000^(i / d_model)))
    - These encodings are added to the input embeddings to provide positional awareness.
    - Dropout is applied after adding positional encodings for regularization.

    What is regularization:
    - Regularization techniques prevent overfitting, ensuring the model generalizes well to unseen data.
    - Examples include dropout, weight decay, and early stopping.
    - Dropout randomly sets a fraction of the elements to zero during training, forcing the model to learn robust representations.

    Why dropout is used here:
    - After adding positional encodings, dropout prevents the model from overfitting on exact positional patterns during training.
    - It encourages the model to learn generalizable patterns that do not depend too heavily on specific positions.

    Parameters:
    - d_model: Dimension of embeddings and positional encodings.
    - seq_len: Maximum sequence length for which positional encodings are precomputed.
    - dropout: Dropout rate applied after adding positional encodings for regularization.

    Example:
    ----------
    Suppose:
        d_model = 4,
        seq_len = 3,
    For positions:
        pos = 0:
            sin(0), cos(0), sin(0), cos(0) = [0, 1, 0, 1]
        pos = 1:
            sin(1/factor), cos(1/factor), ...
        pos = 2:
            sin(2/factor), cos(2/factor), ...
    Resulting positional encoding matrix:
        [[0.0, 1.0, 0.0, 1.0],
         [s, c, s, c],
         [s, c, s, c]]
    where s = sin(pos/factor), c = cos(pos/factor).

    Typical usage:
    - Added to the input embeddings in the Transformer pipeline:
        input_embeddings = InputEmbedding(...)
        pos_encoding = PositionalEncoding(...)
        x = pos_encoding(input_embeddings(x))
    before feeding into Transformer encoder layers.
    """

    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create an empty tensor to store positional encodings of shape (seq_len, d_model)
        # Example: if seq_len=3, d_model=4, this will be a 3x4 matrix initially filled with zeros
        pe = torch.zeros(seq_len, d_model)

        # Create position indices: [0, 1, 2, ..., seq_len-1] with shape (seq_len, 1)
        # Example: if seq_len=3 => position = [[0], [1], [2]]
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)

        # Compute the denominator for sine/cosine frequency scaling:
        # For even indices in the embedding dimension, calculates:
        #   1 / (10000^(2i / d_model))
        # Example: if d_model=4, indices = [0, 2]
        #   div_term = [1.0, 0.1] (approx) controlling how quickly sin/cos wave oscillates across dimensions
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))

        # Apply sin to even indices in the embedding dimensions
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cos to odd indices in the embedding dimensions
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add a batch dimension: shape becomes (1, seq_len, d_model)
        pe = pe.unsqueeze(0)

        # Register as a buffer so it is saved with the model but not updated during training
        self.register_buffer('pe', pe)

    def forward(self, x):
        # Add positional encodings to input embeddings:
        # - x: shape (batch, seq_len, d_model)
        # - self.pe: shape (1, seq_len, d_model), containing precomputed positional encodings
        # - self.pe[:, :x.shape[1], :] selects positional encodings up to the current sequence length
        # - .requires_grad_(False) ensures these encodings are not updated during backpropagation
        # Example:
        # If x.shape = (32, 10, 512), self.pe[:, :10, :] has shape (1, 10, 512),
        # which will broadcast over the batch dimension and be added to x element-wise
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)

        # Apply dropout for regularization to prevent overfitting:
        # Randomly zeroes out some elements during training while scaling others,
        # forcing the model to learn robust representations
        return self.dropout(x)


class FeedForwardBlock(nn.Module):
    """
    A simple feed-forward neural network block used in Transformer models.

    Why use it?
    -----------
    This block is crucial for adding **non-linear transformations** to the model,
    enabling it to learn complex patterns beyond linear relationships.
    After self-attention mixes information across tokens, the feed-forward network
    processes each token independently to refine its representation.

    Why expand from d_model to d_ff and then revert?
    ------------------------------------------------
    - Expanding from d_model (e.g., 512) to a larger dimension d_ff (e.g., 2048)
      allows the model to project the input into a richer, higher-dimensional
      feature space. This gives the network more capacity to capture complex,
      subtle patterns and interactions within each token embedding.
    - After applying non-linearity and dropout in this larger space, the second
      linear layer projects the features back to the original size d_model. This
      ensures the output tensor has the same shape as the input, so it can be
      combined (e.g., added) with other parts of the model in residual connections
      and maintain consistent dimensions throughout the Transformer.

    Numeric intuition:
    - d_model: Embedding size of each token (e.g., 512 or 768)
    - d_ff: Size of the intermediate (hidden) layer, usually 4 times larger than d_model (e.g., 2048)
    - dropout: Probability to randomly zero some outputs for regularization (e.g., 0.1)

    Steps:
    1. Linear1 projects each token embedding from d_model to a higher dimensional space d_ff.
    2. ReLU adds non-linearity, enabling learning of complex functions.
    3. Dropout randomly zeros some activations to prevent overfitting.
    4. Linear2 projects features back to d_model to keep consistent embedding size.

    Input shape: (batch_size, seq_len, d_model)
    Output shape: (batch_size, seq_len, d_model)
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)  # Expand embedding dimension
        self.dropout = nn.Dropout(dropout)       # Randomly zero some activations
        self.linear2 = nn.Linear(d_ff, d_model)  # Project back to original size

    def forward(self, x):
        x = self.linear1(x)       # (batch, seq_len, d_model) -> (batch, seq_len, d_ff)
        x = torch.relu(x)         # Non-linear activation
        x = self.dropout(x)       # Regularization
        out = self.linear2(x)     # (batch, seq_len, d_ff) -> (batch, seq_len, d_model)
        return out


class ResidualConnection(nn.Module):
    """
    Implements a residual connection followed by layer normalization and dropout.

    Why use it?
    -----------
    Residual connections help **prevent the vanishing gradient problem** and
    make training deep networks easier by allowing gradients to flow directly
    through the network. They let the model learn modifications (residuals) to
    the input rather than completely new transformations.

    Layer normalization stabilizes and speeds up training by normalizing
    inputs across the features, ensuring consistent scale and distribution.

    Dropout randomly zeros some elements during training to **reduce overfitting**
    and improve generalization.

    How it works:
    -------------
    1. Normalize the input tensor x to stabilize training.
    2. Pass the normalized input through a sublayer (like self-attention or feed-forward).
    3. Apply dropout to the sublayer output for regularization.
    4. Add the original input x back (residual connection), preserving information
       and helping gradient flow.

    Input shape: (batch_size, seq_len, d_model)
    Output shape: (batch_size, seq_len, d_model)

    Example usage:
    --------------
    Suppose you have a self-attention layer and want to wrap it with residual connection:

        residual_block = ResidualConnection(dropout=0.1)
        attention_layer = MultiHeadSelfAttention(...)  # some attention layer

        # Forward pass:
        x = ...  # input tensor (batch_size, seq_len, d_model)
        out = residual_block(x, attention_layer)

    This applies layer norm on x, passes through attention_layer, applies dropout,
    then adds the original x back as a residual connection.
    """
    def __init__(self, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)      # Regularization by randomly zeroing elements
        self.norm = LayerNormalization()        # Normalize features for stable training

    def forward(self, x, sublayer):
        # Apply layer norm -> sublayer -> dropout -> add residual connection
        return x + self.dropout(sublayer(self.norm(x)))


        
        
import math
import torch
import torch.nn as nn

class MultiHeadAttentionBlock(nn.Module):
    """
    Multi-head attention mechanism used in Transformer models.

    Why use multi-head attention?
    -----------------------------
    Instead of performing a single attention function, multi-head attention splits
    the input embeddings into multiple smaller 'heads'. Each head independently
    attends to different parts of the sequence, allowing the model to capture
    diverse information and relationships in parallel.

    Numeric intuition:
    - d_model: embedding dimension of input tokens (e.g., 512 or 768)
    - num_head: number of attention heads (e.g., 8 or 12)
    - d_k = d_model / num_head: dimension of each head (e.g., 64 if d_model=512 and num_head=8)
    - dropout: dropout probability for regularization (e.g., 0.1)

    How it works step-by-step:
    --------------------------
    1. Linearly project queries (q), keys (k), and values (v) from d_model to d_model.
    2. Split each projection into num_head heads of size d_k.
    3. Compute scaled dot-product attention separately for each head:
       - Attention scores = (Q * Kᵀ) / sqrt(d_k)
       - Apply mask if provided to ignore padding or future tokens.
       - Normalize scores with softmax.
       - Apply dropout on attention weights.
       - Multiply attention weights by values (V).
    4. Concatenate the output of all heads back to shape (batch, seq_len, d_model).
    5. Apply a final linear layer to combine the heads' outputs.

    Input shapes:
    - q, k, v: (batch_size, seq_len, d_model)
    - mask: (batch_size, 1, seq_len, seq_len) or None

    Output shape:
    - (batch_size, seq_len, d_model)
    """

    def __init__(self, d_model: int, num_head: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_head = num_head
        assert d_model % num_head == 0, 'd_model must be divisible by num_head'

        self.d_k = d_model // num_head

        # Linear layers to project input to queries, keys, and values
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # Final linear layer to combine all heads' outputs
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]

        # Compute scaled dot-product attention scores:
        # query shape: (batch, num_head, seq_len, d_k)
        # key shape:   (batch, num_head, seq_len, d_k)
        # key.transpose(-2, -1) shape: (batch, num_head, d_k, seq_len)
        #
        # Matrix multiplication (query @ key^T) gives:
        # attention_score shape: (batch, num_head, seq_len, seq_len)
        #
        # We divide by sqrt(d_k) to scale the dot products for stable gradients.
        attention_score = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply mask if provided: mask zeros out certain positions by assigning large negative values
        if mask is not None:
            attention_score = attention_score.masked_fill(mask == 0, float('-inf'))

        # Softmax normalizes the scores into probabilities
        attention_score = attention_score.softmax(dim=-1)

        # Apply dropout on attention probabilities to regularize
        if dropout is not None:
            attention_score = dropout(attention_score)

        # Multiply attention probabilities by values to get weighted sum
        # Output shape: (batch, num_head, seq_len, d_k)
        return attention_score @ value, attention_score

    def forward(self, q, k, v, mask=None):
        # Linear projections from d_model to d_model
        query = self.w_q(q)  # (batch, seq_len, d_model)
        key = self.w_k(k)    # (batch, seq_len, d_model)
        value = self.w_v(v)  # (batch, seq_len, d_model)

        # Reshape input tensors to prepare for multi-head attention:
        # Original query shape: (batch, seq_len, d_model)
        # We split d_model into (num_head * d_k) and rearrange axes for parallel attention:
        # New shape after view: (batch, seq_len, num_head, d_k)
        # After transpose: (batch, num_head, seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.num_head, self.d_k).transpose(1, 2)
        key = key.view(key.size(0), key.size(1), self.num_head, self.d_k).transpose(1, 2)
        value = value.view(value.size(0), value.size(1), self.num_head, self.d_k).transpose(1, 2)

        # Compute attention and get weighted sum and attention scores
        x, self.attention_score = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)

        # Concatenate heads back:
        # (batch, num_head, seq_len, d_k) -> (batch, seq_len, num_head, d_k) -> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.size(0), -1, self.num_head * self.d_k)

        # Final linear projection
        return self.w_o(x)
    
    
    



class EncoderBlock(nn.Module):
    """
    Encoder block of the Transformer model.

    This block combines multi-head self-attention and a feed-forward neural network
    with residual connections and layer normalization. It processes input sequences,
    enabling the model to capture relationships between tokens regardless of distance.

    Components:
    - self_attention_block: Applies multi-head self-attention to let each token
      attend to other tokens in the sequence.
    - feed_forward_block: Applies a position-wise feed-forward network for
      non-linear transformation and feature extraction.
    - residual_connection: Wraps the above two layers with residual connections
      and layer normalization to stabilize training and preserve input information.

    Why use residual connections here?
    ----------------------------------
    They help prevent gradient vanishing/exploding problems in deep networks,
    allow easier training, and enable the model to learn modifications on top
    of the input rather than completely new representations.

    Args:
        self_attention_block (MultiHeadAttentionBlock): The multi-head attention layer.
        feed_forward_block (FeedForwardBlock): The feed-forward network layer.
        dropout (float): Dropout rate used in residual connections for regularization.
    """

    def __init__(self, self_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        """Initialize the encoder block.

        Sets up the self-attention and feed-forward layers, and creates two residual
        connection wrappers — one for each of these layers.

        Args:
            self_attention_block (MultiHeadAttentionBlock): Multi-head attention layer.
            feed_forward_block (FeedForwardBlock): Feed-forward layer.
            dropout (float): Dropout rate for residual connections.
        """
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        # Two residual connections: one for attention, one for feed-forward
        self.residual_connection = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        """
        Forward pass of the encoder block.

        1. Apply layer normalization on input, then self-attention with source mask,
           apply dropout and add residual connection.
        2. Apply layer normalization on the updated input, then feed-forward network,
           apply dropout and add residual connection.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_len, d_model).
            src_mask (Tensor): Mask tensor to prevent attention to padding or future tokens.

        Returns:
            Tensor: Output tensor of the same shape (batch_size, seq_len, d_model).
        """
        # Self-attention sublayer with residual connection
        x = self.residual_connection[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        # Feed-forward sublayer with residual connection
        x = self.residual_connection[1](x, self.feed_forward_block)
        return x
    
    
    
class Encoder(nn.Module):
    """
    Transformer Encoder consisting of multiple EncoderBlock layers stacked sequentially.

    This component processes the input sequence by passing it through a series of
    encoder blocks, each containing self-attention and feed-forward sublayers,
    wrapped with residual connections and layer normalization.

    After all encoder blocks process the input, a final layer normalization is applied.

    Attributes:
        layers (nn.ModuleList): A list of EncoderBlock layers to apply sequentially.
        norm (LayerNormalization): A layer normalization applied after all encoder blocks.

    Args:
        layers (nn.ModuleList): List of EncoderBlock instances forming the encoder stack.
    """

    def __init__(self, layers: nn.ModuleList) -> None:
        """
        Initialize the Encoder with a stack of encoder blocks.

        Args:
            layers (nn.ModuleList): A ModuleList containing multiple EncoderBlock layers.
        """
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, mask):
        """
        Forward pass through the Encoder.

        The input tensor `x` is passed through each EncoderBlock in sequence,
        with the same source mask applied at each self-attention sublayer.

        After processing by all blocks, the output is normalized once more.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_len, d_model).
            mask (Tensor): Source mask tensor to mask out padding or future tokens during attention.

        Returns:
            Tensor: The normalized output tensor from the encoder stack, same shape as input.
        """
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderBlock(nn.Module):
    """
    Transformer Decoder Block.

    This component forms the building block of the Transformer decoder,
    allowing the model to generate output sequences by attending to the
    previously generated tokens (self-attention) and to the encoder outputs
    (cross-attention) while applying non-linear transformations and
    residual connections for stability and better gradient flow.

    What this block contains:
    --------------------------
    **Masked Self-Attention (`self_attention`)**:
        Each position in the output can attend only to earlier positions,
        preventing the decoder from peeking at future tokens during training.

   **Cross-Attention (`cross_attention`)**:
        Allows the decoder to attend to the encoder's outputs, enabling
        the decoder to focus on relevant encoded input tokens while generating
        output tokens.

   **Feed-Forward Network (`feed_forward_block`)**:
        Applies non-linear transformations to enrich token representations.

   **Residual Connections (`residual_connection`)**:
        Three residual connections wrap:
        - Self-attention
        - Cross-attention
        - Feed-forward block
        to improve training stability and gradient flow.

    Why masking is important:
    --------------------------
    - `tgt_mask`: Prevents the decoder from accessing future tokens during training.
    - `src_mask`: Prevents attending to padding positions in the encoder output.

    Attributes:
        self_attention (MultiHeadAttentionBlock): Masked self-attention layer.
        cross_attention (MultiHeadAttentionBlock): Cross-attention layer.
        feed_forward_block (FeedForwardBlock): Feed-forward network.
        residual_connection (nn.ModuleList): List containing three ResidualConnection wrappers.

    """

    def __init__(self, self_attention: MultiHeadAttentionBlock,
                       cross_attention: MultiHeadAttentionBlock,
                       feed_forward_block: FeedForwardBlock,
                       dropout: float) -> None:
        """
        Initialize the decoder block.

        Args:
            self_attention (MultiHeadAttentionBlock): Masked self-attention layer.
            cross_attention (MultiHeadAttentionBlock): Cross-attention layer.
            feed_forward_block (FeedForwardBlock): Feed-forward network.
            dropout (float): Dropout rate for residual connections.
        """
        super().__init__()
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.feed_forward_block = feed_forward_block
        self.residual_connection = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        Forward pass for the decoder block.

        Processing Steps:
        -----------------
       Apply masked self-attention:
            Each token attends to previous tokens only, using `tgt_mask`,
            wrapped with residual connection and layer normalization.

       Apply cross-attention:
            Each token attends to the encoder output using `src_mask`,
            allowing the decoder to utilize information from the input sequence,
            wrapped with residual connection and layer normalization.

       Apply feed-forward network:
            Applies non-linear transformation to each token,
            wrapped with residual connection and layer normalization.

        Args:
            x (Tensor): Decoder input tensor of shape (batch_size, tgt_seq_len, d_model).
            encoder_output (Tensor): Encoder output tensor of shape (batch_size, src_seq_len, d_model).
            src_mask (Tensor): Source mask for the encoder output attention.
            tgt_mask (Tensor): Target mask for masked self-attention in the decoder.

        Returns:
            Tensor: Output tensor from the decoder block of shape (batch_size, tgt_seq_len, d_model).
        """
        # Masked self-attention with residual connection
        x = self.residual_connection[0](x, lambda x: self.self_attention(x, x, x, tgt_mask))

        # Cross-attention with encoder output and residual connection
        x = self.residual_connection[1](x, lambda x: self.cross_attention(x, encoder_output, encoder_output, src_mask))

        # Feed-forward network with residual connection
        x = self.residual_connection[2](x, self.feed_forward_block)

        return x


class Decoder(nn.Module):
    """
    Transformer Decoder.

    This component consists of a stack of `DecoderBlock` layers that process
    the target sequence during training or inference to generate output sequences.

    The decoder:
    -------------
    Allows each output token to attend to previous output tokens (masked self-attention).
    Allows each output token to attend to the encoder's output (cross-attention).
    Applies a feed-forward network to enrich token representations.
    Uses residual connections and layer normalization for stability and effective training.

    Attributes:
        layers (nn.ModuleList): A list of stacked DecoderBlock layers applied sequentially.
        norm (LayerNormalization): Layer normalization applied after all decoder blocks.

    Why do we use a stack of decoder blocks?
    ----------------------------------------
    Each decoder block learns different hierarchical representations and relationships,
    enabling the model to generate contextually appropriate and coherent output tokens
    while attending to relevant parts of the input sequence.

    """

    def __init__(self, layers: nn.ModuleList) -> None:
        """
        Initialize the Decoder.

        Args:
            layers (nn.ModuleList): A ModuleList containing multiple DecoderBlock layers,
                                    forming the decoder stack.
        """
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        Forward pass through the Decoder.

        Processing Steps:
        -----------------
       The input tensor `x` is passed sequentially through each DecoderBlock in `self.layers`.
       Each block applies masked self-attention, cross-attention with encoder outputs,
            and a feed-forward transformation with residual connections and layer normalization.
       After passing through all decoder blocks, a final layer normalization is applied.

        Args:
            x (Tensor): Target input tensor of shape (batch_size, tgt_seq_len, d_model).
            encoder_output (Tensor): Encoder output tensor of shape (batch_size, src_seq_len, d_model).
            src_mask (Tensor): Source mask to prevent attending to padding tokens in encoder output.
            tgt_mask (Tensor): Target mask to prevent attending to future tokens during training.

        Returns:
            Tensor: The normalized output tensor from the decoder stack,
                    shape (batch_size, tgt_seq_len, d_model).
        """
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)
    
class ProjectionLayer(nn.Module):
    """
    Projection layer for Transformer language modeling.

    Purpose:
    --------
    After the decoder outputs hidden states of shape (batch, seq_len, d_model),
    we need to map these hidden representations to a distribution over the
    target vocabulary to predict the next token in the sequence.

    This layer applies a **linear transformation** to project the d_model dimension
    to `vocab_size`, followed by a `log_softmax` to obtain log-probabilities over tokens.

    Why use log_softmax?
    ---------------------
    - Produces log-probabilities required for training with **Negative Log Likelihood (NLL) loss**,
      which is numerically stable and widely used for language modeling tasks.

    Attributes:
        projection (nn.Linear): Linear layer mapping (d_model) --> (vocab_size).

    Args:
        d_model (int): Dimensionality of the model embeddings.
        vocab_size (int): Size of the target vocabulary.
    """

    def __init__(self, d_model: int, vocab_size: int) -> None:
        """
        Initialize the ProjectionLayer.

        Args:
            d_model (int): Embedding dimension from the decoder output.
            vocab_size (int): Size of the vocabulary for prediction.
        """
        super().__init__()
        self.projection = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        Forward pass for the ProjectionLayer.

        Processing:
        -----------
        Applies a linear projection to convert decoder outputs to vocabulary logits.
        Applies log_softmax to convert logits to log-probabilities over the vocabulary.

        Example Shape Transformation:
        -----------------------------
        Input:
            x: (batch_size=2, seq_len=5, d_model=512)
        After projection:
            (2, 5, vocab_size=10000)
        After log_softmax:
            (2, 5, 10000) representing log-probabilities for each token position.

        Args:
            x (Tensor): Decoder output tensor of shape (batch, seq_len, d_model).

        Returns:
            Tensor: Log-probabilities over the vocabulary of shape (batch, seq_len, vocab_size).
        """
        # (batch, seq_len, d_model) --> (batch, seq_len, vocab_size)
        return torch.log_softmax(self.projection(x), dim=-1)
    
    
    
class Transformer(nn.Module):
    """
    Full Transformer Model for Sequence-to-Sequence Tasks (e.g., Translation).

    The Transformer architecture uses:
    -----------------------------------
    An **encoder** to process the input (source) sequence.
    A **decoder** to generate the output (target) sequence.
    **Input embeddings** to convert tokens to vectors.
    **Positional encodings** to inject token position information.
    A **projection layer** to map decoder outputs to vocabulary probabilities.

    Attributes:
        encoder (Encoder): Processes source sequence to produce encoded representations.
        decoder (Decoder): Generates target sequence using encoder outputs and previous target tokens.
        src_embed (InputEmbedding): Embedding layer for the source sequence.
        tgt_embed (InputEmbedding): Embedding layer for the target sequence.
        src_pos (PositionalEncoding): Adds positional encodings to source embeddings.
        tgt_pos (PositionalEncoding): Adds positional encodings to target embeddings.
        projection_layer (ProjectionLayer): Maps decoder outputs to log-probabilities over vocabulary.

    Why positional encoding?
    -------------------------
    Transformers have no recurrence, so positional encoding is required to let
    the model capture token order.

    Why separate encode/decode/project methods?
    -------------------------------------------
    Improves modularity:
    - `encode`: For preprocessing source sequences.
    - `decode`: For generating target representations.
    - `project`: For producing final vocabulary probabilities.

    """

    def __init__(self, encoder: Encoder, decoder: Decoder,
                 src_embed: InputEmbedding, tgt_embed: InputEmbedding,
                 src_pos: PositionalEncoding, tgt_pos: PositionalEncoding,
                 projection_layer: ProjectionLayer) -> None:
        """
        Initialize the Transformer model.

        Args:
            encoder (Encoder): The encoder module.
            decoder (Decoder): The decoder module.
            src_embed (InputEmbedding): Source embedding layer.
            tgt_embed (InputEmbedding): Target embedding layer.
            src_pos (PositionalEncoding): Source positional encoding.
            tgt_pos (PositionalEncoding): Target positional encoding.
            projection_layer (ProjectionLayer): Layer projecting decoder outputs to vocabulary.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        """
        Encode the source sequence:
        Embeds tokens, adds positional encoding, and processes through the encoder stack.

        Args:
            src (Tensor): Source sequence tensor of shape (batch_size, src_seq_len).
            src_mask (Tensor): Source mask tensor.

        Returns:
            Tensor: Encoded source representation of shape (batch_size, src_seq_len, d_model).
        """
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, encoder_output, src_mask, tgt, tgt_mask):
        """
        Decode the target sequence:
        Embeds tokens, adds positional encoding, and processes through the decoder stack.

        Args:
            encoder_output (Tensor): Output from the encoder.
            src_mask (Tensor): Source mask.
            tgt (Tensor): Target sequence tensor of shape (batch_size, tgt_seq_len).
            tgt_mask (Tensor): Target mask.

        Returns:
            Tensor: Decoder output of shape (batch_size, tgt_seq_len, d_model).
        """
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x):
        """
        Project decoder outputs to vocabulary probabilities.

        Args:
            x (Tensor): Decoder output of shape (batch_size, tgt_seq_len, d_model).

        Returns:
            Tensor: Log-probabilities over the target vocabulary of shape (batch_size, tgt_seq_len, vocab_size).
        """
        return self.projection_layer(x)

def build_transformer(src_vocab_size: int, tgt_vocab_size: int, src_seq_len: int, tgt_seq_len: int,
                      d_model: int = 512, N: int = 6, h: int = 8, dropout: float = 0.1, d_ff: int = 2048) -> Transformer:
    """
    Build and initialize a Transformer model.

    Constructs:
    -----------
    Input embedding layers for source and target.
    Positional encoding layers for source and target.
    Encoder with N EncoderBlocks.
    Decoder with N DecoderBlocks.
    Projection layer mapping decoder outputs to target vocabulary.

    Applies Xavier Uniform initialization to parameters with dimension > 1
    for stable training.

    Why use Xavier Uniform initialization?
    ---------------------------------------
    - Ensures that the variance of outputs of each layer is approximately equal to the variance of its inputs,
      preventing vanishing or exploding gradients during deep network training.
    - Particularly effective for layers using linear activations (or ReLU variants),
      helping gradients flow consistently throughout the Transformer.

    Args:
        src_vocab_size (int): Size of source vocabulary.
        tgt_vocab_size (int): Size of target vocabulary.
        src_seq_len (int): Source sequence length.
        tgt_seq_len (int): Target sequence length.
        d_model (int, optional): Embedding/hidden dimension. Default 512.
        N (int, optional): Number of encoder/decoder layers. Default 6.
        h (int, optional): Number of attention heads. Default 8.
        dropout (float, optional): Dropout rate. Default 0.1.
        d_ff (int, optional): Feed-forward network hidden size. Default 2048.

    Returns:
        Transformer: The constructed and initialized Transformer model.
    """

    # Input embedding layers
    src_embed = InputEmbedding(d_model, src_vocab_size)
    tgt_embed = InputEmbedding(d_model, tgt_vocab_size)

    # Positional encoding layers
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

    # Encoder blocks
    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        encoder_block = EncoderBlock(encoder_self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    # Decoder blocks
    decoder_blocks = []
    for _ in range(N):
        decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    # Encoder and Decoder
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))

    # Projection layer
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    # Construct Transformer
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)

    # Xavier Uniform initialization for stable training
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer


