import numpy as np

# float32 is about twice as fast as float64. The gradient check switches to float64.
DTYPE = np.float32


class EmbeddingLayer:
    def __init__(self, vocab_size, embedding_dim):
        self.embeddings = (np.random.randn(vocab_size, embedding_dim) * 0.02).astype(DTYPE)
        self.inputs = None

        self.grad_embeddings = np.zeros_like(self.embeddings)

    def forward(self, inputs):
        self.inputs = inputs
        return self.embeddings[inputs]

    def backward(self, grad_output):
        self.grad_embeddings.fill(0)

        np.add.at(self.grad_embeddings, self.inputs, grad_output)


class PositionalEncodings:
    def __init__(self, embedding_dim):
        self.embedding_dim = embedding_dim

    def forward(self, inputs):
        B, T, D = inputs.shape

        pos = np.arange(T)[:, np.newaxis]
        denominator = (np.arange(D) // 2 * 2) / D
        denominator = 1 / (10000**denominator)
        denominator = denominator[np.newaxis, :]

        inner = pos * denominator
        pe_sin = np.sin(inner)
        pe_cos = np.cos(inner)

        pe_sin[:, 1::2] = 0
        pe_cos[:, 0::2] = 0

        positional_encodings = pe_sin + pe_cos

        return inputs + positional_encodings[np.newaxis, ...].astype(inputs.dtype)

    def backward(self, grad_output):
        grad_inputs = grad_output
        return grad_inputs


class Softmax:
    def __init__(self):
        self.softmax_out = None

    def forward(self, inputs):
        max_logit = np.max(inputs, axis=-1, keepdims=True)
        exp_values = np.exp(inputs - max_logit)

        softmax_out = exp_values / np.sum(exp_values, axis=-1, keepdims=True)

        self.softmax_out = softmax_out
        return softmax_out

    def backward(self, grad_output):
        grad_inputs = self.softmax_out * (
            grad_output - np.sum(grad_output * self.softmax_out, axis=-1, keepdims=True)
        )

        return grad_inputs


class CrossEntropyLossWithSoftmax:
    def __init__(self):
        self.lse = None
        self.logits_flat = None
        self.labels_flat = None

    def forward(self, logits, labels):
        assert len(logits.shape) == 3

        B, T, V = logits.shape

        logits_flat = logits.reshape(B * T, V)
        labels_flat = labels.reshape(B * T)

        max_float = np.max(logits_flat, axis=1, keepdims=True)
        diff = logits_flat - max_float

        lse = max_float + np.log(np.sum(np.exp(diff), axis=1, keepdims=True))
        correct_logits = logits_flat[np.arange(B * T), labels_flat]

        log_softmax = np.expand_dims(correct_logits, axis=-1) - lse

        self.lse = lse
        self.logits_flat = logits_flat
        self.labels_flat = labels_flat
        self.B = B
        self.T = T
        self.V = V

        return -np.sum(log_softmax) / (B * T)

    def backward(self):
        N = self.B * self.T

        max_logits = np.max(self.logits_flat, axis=1, keepdims=True)

        exp_values = np.exp(self.logits_flat - max_logits)

        probs = exp_values / np.sum(exp_values, axis=1, keepdims=True)

        probs[np.arange(N), self.labels_flat] -= 1

        grad_logits = probs / N

        return grad_logits.reshape(self.B, self.T, self.V)


class Linear:
    def __init__(self, input_units, output_units, include_bias=True):
        self.weights = (np.random.randn(input_units, output_units) * 0.02).astype(DTYPE)
        if include_bias:
            self.bias = np.zeros((1, output_units), dtype=DTYPE)
            self.grad_bias = np.zeros_like(self.bias)
        self.inputs = None
        self.include_bias = include_bias

        self.grad_weights = np.zeros_like(self.weights)

    def forward(self, inputs):
        self.inputs = inputs
        if self.include_bias:
            return inputs @ self.weights + self.bias
        else:
            return inputs @ self.weights

    def backward(self, grad_output):
        X = self.inputs
        G = grad_output

        X = X.reshape(-1, X.shape[-1])
        G = G.reshape(-1, G.shape[-1])

        self.grad_weights = X.T @ G

        if self.include_bias:
            self.grad_bias = np.sum(G, axis=0, keepdims=True)

        grad_inputs = grad_output @ self.weights.T

        return grad_inputs


class MultiHeadAttention:
    def __init__(self, dim_in, dim_out, n_heads):
        assert dim_out % n_heads == 0

        self.dim_in = dim_in
        self.dim_out = dim_out
        self.n_heads = n_heads
        self.head_dim = dim_out // n_heads

        self.query_linear = Linear(dim_in, dim_out, include_bias=False)
        self.key_linear = Linear(dim_in, dim_out, include_bias=False)
        self.value_linear = Linear(dim_in, dim_out, include_bias=False)

        self.softmax = Softmax()

        self.final_projection = Linear(dim_out, dim_out, include_bias=False)

        self.queries_matrix = None
        self.keys_matrix = None
        self.values_matrix = None
        self.attention_weights = None

    def forward(self, inputs, mask=None):
        B, T, D = inputs.shape

        # 1. Generate Q, K, V
        queries = self.query_linear.forward(inputs)
        keys = self.key_linear.forward(inputs)
        values = self.value_linear.forward(inputs)

        # 2. Split into multiple heads
        # (B, T, dim_out) -> (B, T, heads, head_dim)
        queries = queries.reshape(B, T, self.n_heads, self.head_dim)
        keys = keys.reshape(B, T, self.n_heads, self.head_dim)
        values = values.reshape(B, T, self.n_heads, self.head_dim)

        # 3. Rearrange dimensions
        # (B, T, heads, head_dim)
        # -> (B, heads, T, head_dim)
        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        # 4. Calculate attention scores
        attention_scores = queries @ keys.transpose(0, 1, 3, 2)

        # 5. Scale scores
        attention_scores /= np.sqrt(self.head_dim)

        # 6. Apply mask if provided
        if mask is not None:
            attention_scores += mask

        # 7. Apply softmax
        attention_weights = self.softmax.forward(attention_scores)

        # 8. Multiply attention weights by values
        final_vector = attention_weights @ values

        # 9. Combine all heads
        # (B, heads, T, head_dim)
        # -> (B, T, heads, head_dim)
        final_vector = final_vector.transpose(0, 2, 1, 3)

        # -> (B, T, dim_out)
        final_vector = final_vector.reshape(B, T, self.dim_out)

        # 10. Final linear projection
        final_vector = self.final_projection.forward(final_vector)

        # Cache intermediate values
        self.queries_matrix = queries
        self.keys_matrix = keys
        self.values_matrix = values
        self.attention_weights = attention_weights

        return final_vector

    def backward(self, grad_output):
        B, T, _ = grad_output.shape

        # 1. Final projection
        grad = self.final_projection.backward(grad_output)

        # 2. Undo head combination
        grad = grad.reshape(B, T, self.n_heads, self.head_dim)
        grad = grad.transpose(0, 2, 1, 3)

        # 3. Attention weights @ Values
        grad_attention = grad @ self.values_matrix.transpose(0, 1, 3, 2)

        grad_values = self.attention_weights.transpose(0, 1, 3, 2) @ grad

        # 4. Softmax backward
        grad_scores = self.softmax.backward(grad_attention)

        # 5. Scaled attention scores
        grad_scores /= np.sqrt(self.head_dim)

        grad_queries = grad_scores @ self.keys_matrix

        grad_keys = grad_scores.transpose(0, 1, 3, 2) @ self.queries_matrix

        # 6. Undo head splitting and transposing
        grad_queries = grad_queries.transpose(0, 2, 1, 3)
        grad_keys = grad_keys.transpose(0, 2, 1, 3)
        grad_values = grad_values.transpose(0, 2, 1, 3)

        grad_queries = grad_queries.reshape(B, T, self.dim_out)
        grad_keys = grad_keys.reshape(B, T, self.dim_out)
        grad_values = grad_values.reshape(B, T, self.dim_out)

        # 7. Q, K, V Linear backward
        grad_q_input = self.query_linear.backward(grad_queries)
        grad_k_input = self.key_linear.backward(grad_keys)
        grad_v_input = self.value_linear.backward(grad_values)

        # 8. Combine input gradients
        grad_inputs = grad_q_input + grad_k_input + grad_v_input

        return grad_inputs


class LayerNormalization:
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.gain = np.ones((1, input_dim), dtype=DTYPE)
        self.bias = np.zeros((1, input_dim), dtype=DTYPE)

        self.mean = None
        self.mu = None
        self.var = None
        self.std = None
        self.out = None

        self.grad_gain = np.zeros_like(self.gain)
        self.grad_bias = np.zeros_like(self.bias)

    def forward(self, inputs):
        epsilon = 1e-5

        self.mean = (1 / self.input_dim) * np.sum(inputs, axis=-1, keepdims=True)
        self.mu = inputs - self.mean
        self.var = (1 / self.input_dim) * np.sum(
            np.square(self.mu), axis=-1, keepdims=True
        )
        self.std = np.sqrt(self.var + epsilon)
        self.out = self.gain * (self.mu / self.std) + self.bias

        return self.out

    def backward(self, grad_output):

        # 1. Normalize inputs
        x_hat = self.mu / self.std

        # 2. Gradient w.r.t. gain
        self.grad_gain = np.sum(grad_output * x_hat, axis=(0, 1)).reshape(1, -1)

        # 3. Gradient w.r.t. bias
        self.grad_bias = np.sum(grad_output, axis=(0, 1)).reshape(1, -1)

        # 4. Gradient w.r.t. input
        grad = grad_output * self.gain

        grad_inputs = (1 / self.std) * (
            grad
            - np.mean(grad, axis=-1, keepdims=True)
            - x_hat * np.mean(grad * x_hat, axis=-1, keepdims=True)
        )

        return grad_inputs


class ReLU:
    def __init__(self):
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        return np.maximum(0, inputs)

    def backward(self, grad_output):
        grad_inputs = grad_output * (self.inputs > 0)
        return grad_inputs


class FeedForwardNetwork:
    def __init__(self, input_units, hidden_units, output_units):
        self.linear1 = Linear(input_units, hidden_units)
        self.activation = ReLU()
        self.linear2 = Linear(hidden_units, output_units)

    def forward(self, inputs):
        x = self.linear1.forward(inputs)
        x = self.activation.forward(x)
        x = self.linear2.forward(x)
        return x

    def backward(self, grad_output):
        grad = self.linear2.backward(grad_output)
        grad = self.activation.backward(grad)
        grad = self.linear1.backward(grad)

        return grad


class TransformerBlock:
    def __init__(self, d_model, n_heads, ln_pos="post", res_weight_init_scale=1):
        self.ln_pos = ln_pos
        self.multi_head_attention = MultiHeadAttention(d_model, d_model, n_heads)
        self.layernorm1 = LayerNormalization(d_model)

        self.ffn = FeedForwardNetwork(d_model, 4 * d_model, d_model)
        self.layernorm2 = LayerNormalization(d_model)

        self.multi_head_attention.final_projection.weights *= res_weight_init_scale
        self.ffn.linear2.weights *= res_weight_init_scale

    def forward(self, inputs, mask_attention=None, padding_mask=None):
        if self.ln_pos == "post":
            out = inputs + self.multi_head_attention.forward(
                inputs, mask=mask_attention
            )
            out = self.layernorm1.forward(out)
            out = out + self.ffn.forward(out)
            out = self.layernorm2.forward(out)

        elif self.ln_pos == "pre":
            out = inputs + self.multi_head_attention.forward(
                self.layernorm1.forward(inputs), mask=mask_attention
            )
            out = out + self.ffn.forward(self.layernorm2.forward(out))

        return out

    def backward(self, grad_output):
        if self.ln_pos == "post":

            grad = self.layernorm2.backward(grad_output)

            grad_ffn = self.ffn.backward(grad)
            grad = grad + grad_ffn

            grad = self.layernorm1.backward(grad)

            grad_attention = self.multi_head_attention.backward(grad)
            grad = grad + grad_attention

            return grad

        elif self.ln_pos == "pre":

            grad_ffn = self.ffn.backward(grad_output)
            grad_norm2 = self.layernorm2.backward(grad_ffn)
            grad = grad_output + grad_norm2

            grad_attention = self.multi_head_attention.backward(grad)
            grad_norm1 = self.layernorm1.backward(grad_attention)
            grad = grad + grad_norm1

            return grad


class GPT:
    def __init__(self, vocab_size, blocks, d_model, n_heads, ln_position="pre"):
        self.vocab_size = vocab_size

        # Decoder
        self.embedding_layer = EmbeddingLayer(vocab_size, embedding_dim=d_model)
        self.positional_encodings_decoder = PositionalEncodings(d_model)
        res_weight_init_scale = (2 * blocks) ** (-0.5)
        self.decoder_blocks = [
            TransformerBlock(d_model, n_heads, ln_position, res_weight_init_scale)
            for _ in range(blocks)
        ]

        self.final_layernorm = LayerNormalization(d_model)
        self.final_linear = Linear(d_model, self.vocab_size)
        self.loss_function = CrossEntropyLossWithSoftmax()

    def forward(self, input_tokens_decoder, mask_attention=None, padding_mask=None):
        # Decoder forward
        out_d = self.embedding_layer.forward(input_tokens_decoder)
        out_d = self.positional_encodings_decoder.forward(out_d)

        for decoder in self.decoder_blocks:
            out_d = decoder.forward(
                inputs=out_d, mask_attention=mask_attention, padding_mask=padding_mask
            )

        out = self.final_layernorm.forward(out_d)
        return self.final_linear.forward(out)

    def backward(self):
        grad = self.loss_function.backward()

        grad = self.final_linear.backward(grad)

        grad = self.final_layernorm.backward(grad)

        for decoder in reversed(self.decoder_blocks):
            grad = decoder.backward(grad)

        grad = self.positional_encodings_decoder.backward(grad)

        self.embedding_layer.backward(grad)

    def parameters(self):
        params = [
            (self.embedding_layer.embeddings, self.embedding_layer.grad_embeddings),
            (self.final_layernorm.gain, self.final_layernorm.grad_gain),
            (self.final_layernorm.bias, self.final_layernorm.grad_bias),
            (self.final_linear.weights, self.final_linear.grad_weights),
            (self.final_linear.bias, self.final_linear.grad_bias),
        ]

        for block in self.decoder_blocks:
            for linear in (
                block.multi_head_attention.query_linear,
                block.multi_head_attention.key_linear,
                block.multi_head_attention.value_linear,
                block.multi_head_attention.final_projection,
            ):
                params.append((linear.weights, linear.grad_weights))

            for ln in (block.layernorm1, block.layernorm2):
                params.append((ln.gain, ln.grad_gain))
                params.append((ln.bias, ln.grad_bias))

            for linear in (block.ffn.linear1, block.ffn.linear2):
                params.append((linear.weights, linear.grad_weights))
                if linear.include_bias:
                    params.append((linear.bias, linear.grad_bias))

        return params


class AdamW:
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.01,
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay

        self.t = 0

        self.m = {}
        self.v = {}

    def step(self, parameters):
        self.t += 1

        for param, grad in parameters:
            key = id(param)

            if key not in self.m:
                self.m[key] = np.zeros_like(param)
                self.v[key] = np.zeros_like(param)

            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad

            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * np.square(grad)

            m_corrected = self.m[key] / (1 - self.beta1**self.t)
            v_corrected = self.v[key] / (1 - self.beta2**self.t)

            # No weight decay on biases and LayerNorm gains (shape (1, D)).
            decay = self.weight_decay if param.shape[0] > 1 else 0.0

            param -= self.learning_rate * (
                m_corrected / (np.sqrt(v_corrected) + self.epsilon)
                + decay * param
            )

    def state_dict(self, parameters):
        return {
            "t": self.t,
            "m": [self.m.get(id(p), np.zeros_like(p)).copy() for p, _ in parameters],
            "v": [self.v.get(id(p), np.zeros_like(p)).copy() for p, _ in parameters],
        }

    def load_state_dict(self, state, parameters):
        self.t = int(state["t"])
        self.m = {}
        self.v = {}

        for i, (param, _) in enumerate(parameters):
            key = id(param)
            self.m[key] = state["m"][i].copy()
            self.v[key] = state["v"][i].copy()
