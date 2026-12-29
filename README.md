# GMSK-Hard-Detection

## Memory-Aware Neural Architectures for Hard GMSK Detection

**Scientific research project — M2 SAR, CentraleSupélec / Université Paris-Saclay, December 2026**  
**Supervisor:** Marwane Rezzouki  
**Team:** Alexis, Justin and Meidi Lefki  
**Meidi Lefki's contribution:** lightweight CNN–GNN and CNN–GAT receivers, temporal graph construction, message passing, attention, ablation studies and computational benchmarking.

This project investigates neural sequence-to-sequence receivers for Gaussian Minimum Shift Keying (GMSK). The objective is to recover uncoded binary information directly from received complex I/Q waveforms while exploiting the intrinsic memory of continuous-phase modulation (CPM).

The central research question is:

> How can neural receiver architectures exploit GMSK modulation memory while balancing detection accuracy, parameter count, computational complexity and inference latency?

The experimental comparison covers CNN, CNN–LSTM, CNN–BiLSTM, CNN–GNN and CNN–GAT detectors. The graph-based contribution explicitly models dependencies between symbol intervals using trainable message-passing operators rather than recurrence.

## 1. Mathematical foundations: from CPM to GMSK

Let $\mathbf b=(b_0,\ldots,b_{K-1})\in\{0,1\}^{K}$ denote the transmitted bit sequence and let $a_k=2b_k-1\in\{-1,+1\}$ be the corresponding bipolar symbols. A complex-baseband CPM waveform is

$$
s(t;\mathbf a)=A\exp\left(j\phi(t;\mathbf a)\right),\qquad
\phi(t;\mathbf a)=2\pi h\sum_k a_k q(t-kT),
$$

where $T$ is the symbol duration, $A$ the constant envelope, $h$ the modulation index, $g(t)$ the frequency pulse, and $q(t)$ its integral:

$$
q(t)=\int_{-\infty}^{t}g(\tau)\,d\tau,
\qquad \int_{-\infty}^{+\infty}g(\tau)\,d\tau=\frac12.
$$

The instantaneous frequency offset is the derivative of the phase:

$$
\Delta f(t)=\frac{1}{2\pi}\frac{d\phi(t)}{dt}
=h\sum_k a_k g(t-kT).
$$

For MSK, $h=1/2$ and the rectangular frequency pulse is $g(t)=1/(2T)$ for $0\le t<T$ and zero otherwise. The frequency offset is then $\pm1/(4T)$ during a symbol interval. GMSK retains $h=1/2$ but uses Gaussian pulse shaping, spreading each symbol's contribution over neighboring intervals to improve spectral containment.

For an ideal Gaussian pulse the tails have infinite support; in the simulation it is truncated to a finite duration of $L_g$ symbol intervals. With a causal pulse shift convention and $t=kT+\tau$, $0\le\tau<T$, the phase (apart from an initial phase) can be separated into an accumulated state and contributions of still-active symbols:

$$
\begin{aligned}
\phi(kT+\tau)&=\theta_k+2\pi h\sum_{m=0}^{L_g-1}a_{k-m}q(mT+\tau),\\
\theta_k&=\pi h\sum_{u\le k-L_g}a_u\pmod{2\pi}.
\end{aligned}
$$

This is the motivation for memory-aware detection: phase continuity carries a state across symbol boundaries, and Gaussian shaping couples adjacent symbol intervals. The frequency pulse has finite effective support after truncation, but the accumulated phase state is not simply a finite window of recent samples. A graph node represents an **observation interval**, not an isolated independent transmitted symbol.

### Channel model

The reference AWGN model is

$$
r(t)=s(t;\mathbf a)+w(t),\qquad w(t)\text{ complex AWGN}.
$$

More generally, a time-varying multipath channel can be represented as

$$
r(t)=\sum_{p=0}^{P_c-1}c_p(t)s(t-\tau_p;\mathbf a)+w(t),
$$

where $c_p(t)$ and $\tau_p$ are the gain and delay of path $p$. The final common benchmark considers four simulated tapped-delay-line (TDL) channel profiles. Multipath can introduce additional dependencies beyond the modulation memory itself.

## 2. System configuration and detection problem

| Parameter | Value in the common graph / final benchmark |
|---|---:|
| Modulation | Binary GMSK |
| Modulation index $h$ | 0.5 |
| Gaussian bandwidth–time product $BT$ | 0.3 |
| Truncated pulse length $L_g$ | 4 symbols |
| Oversampling factor $S$ | 4 samples/symbol |
| Frame length $K$ | 80 bits |
| Complex samples per frame $KS$ | 320 |
| Input channels | I and Q |
| Classes | 0 and 1 |
| Final evaluation | Four simulated TDL profiles |

The initial CNN study also used a separate 100-bit / 400-sample AWGN dataset. Its standalone experimental results should not be mixed with the common 80-bit TDL benchmark below.

### I/Q representation and detection objective

For each frame let $r[n]=r(nT/S)$, $n=0,\ldots,KS-1$. The neural receiver operates on a real-valued representation of the complex waveform:

$$
X=\begin{bmatrix}
\Re(r[0])&\cdots&\Re(r[KS-1])\\
\Im(r[0])&\cdots&\Im(r[KS-1])
\end{bmatrix}\in\mathbb R^{2\times KS}.
$$

For batch size $B$, the two-logit detectors implement the mapping

$$
f_\theta:\mathbb R^{B\times2\times320}
\longrightarrow\mathbb R^{B\times80\times2},
\qquad \widehat b_{n,k}=\arg\max_{c\in\{0,1\}}z_{n,k,c}.
$$

This is a sequence-to-sequence **hard bit detection** problem: the network predicts one bit per symbol interval. Under equal bit-error costs, the ideal bitwise decision is $\widehat b_k=\arg\max_b P(b_k=b\mid X)$; neural logits provide a learned approximation. No explicit channel decoder is involved.

## 3. Receiver architectures

| Model | Temporal modeling mechanism |
|---|---|
| CNN | Hierarchical 1D convolutions and temporal downsampling |
| CNN–LSTM | Convolutional features followed by a recurrent state |
| CNN–BiLSTM | Convolutional features and bidirectional recurrence |
| CNN–GNN | Fixed temporal graph with normalized neighbor aggregation |
| CNN–GAT | Temporal graph with learned, observation-dependent attention |

### 3.1 CNN front-end

A real-valued 1D convolution operating on $C_{in}$ channels has weights $W\in\mathbb R^{C_{out}\times C_{in}\times F}$ and bias $\beta\in\mathbb R^{C_{out}}$. Using the deep-learning cross-correlation convention,

$$
Y_{f,t}=\beta_f+\sum_{c=1}^{C_{in}}\sum_{u=0}^{F-1}W_{f,c,u}X_{c,ts+u-p},
$$

where $F$, $s$ and $p$ are kernel size, stride and padding. For dilation one the output length is

$$
N_{out}=\left\lfloor\frac{N_{in}+2p-F}{s}\right\rfloor+1.
$$

The standalone CNN uses convolutional feature extraction, batch normalization, GELU activations, strided downsampling and a final binary classification head. Its standalone architecture used a single logit per bit; a single binary logit can be converted to the equivalent two-logit representation $[0,z]$ if a common two-class interface is needed.

### 3.2 CNN–LSTM and CNN–BiLSTM

Let $x_k\in\mathbb R^{d_c}$ denote the convolutional features associated with interval $k$. An LSTM with hidden size $d_h$ learns input, forget and output gates, as well as a candidate cell state:

$$
\begin{aligned}
i_k&=\sigma(W_i x_k+U_i h_{k-1}+b_i),\\
f_k&=\sigma(W_f x_k+U_f h_{k-1}+b_f),\\
o_k&=\sigma(W_o x_k+U_o h_{k-1}+b_o),\\
\widetilde c_k&=\tanh(W_c x_k+U_c h_{k-1}+b_c),\\
c_k&=f_k\odot c_{k-1}+i_k\odot\widetilde c_k,\\
h_k&=o_k\odot\tanh(c_k).
\end{aligned}
$$

For each gate, $W_*\in\mathbb R^{d_h\times d_c}$, $U_*\in\mathbb R^{d_h\times d_h}$ and $b_*\in\mathbb R^{d_h}$ (the effective bias is written as one vector). The cell and hidden states belong to $\mathbb R^{d_h}$.

The saved CNN–LSTM model uses two convolutions, one unidirectional LSTM layer and a linear classifier:

| Stage | Output shape |
|---|---|
| Input | $B\times2\times320$ |
| Conv1D $(2\to16,F=4,s=4,p=0)$ | $B\times16\times80$ |
| Conv1D $(16\to16,F=3,s=1,p=1)$ | $B\times16\times80$ |
| Transpose + LSTM $(16\to128)$ | $B\times80\times128$ |
| Linear $(128\to2)$ | $B\times80\times2$ |

The CNN–BiLSTM combines the forward and backward states:

$$
h_k^{\mathrm{bi}}=[\overrightarrow{h}_k;\overleftarrow{h}_k]\in\mathbb R^{2d_h},
\qquad z_k=W_o^{\mathrm{cls}}h_k^{\mathrm{bi}}+\beta_o.
$$

In the final benchmark its hidden size is 128 per direction, producing a 256-dimensional recurrent representation before classification. Bidirectional processing uses future observations and is therefore a block receiver rather than a strictly causal streaming detector.

## 4. Graph-based neural receivers — main contribution

### 4.1 Symbol-level feature extraction

Each frame is represented by $K=80$ graph nodes, one per received symbol interval. The local observation at node $i$ is

$$
X_i=\begin{bmatrix}
\Re(r[iS])&\cdots&\Re(r[iS+S-1])\\
\Im(r[iS])&\cdots&\Im(r[iS+S-1])
\end{bmatrix}\in\mathbb R^{2\times4}.
$$

A shared Conv1D with four filters, kernel size 3, stride 1 and no padding transforms $X_i$ into four feature maps of length two. Its parameter tensor is $W_{\mathrm{CNN}}\in\mathbb R^{4\times2\times3}$, with bias $\beta_{\mathrm{CNN}}\in\mathbb R^4$.

$$
N_{out}=\left\lfloor\frac{4-3}{1}\right\rfloor+1=2,
\qquad d_0=4\times2=8.
$$

With LeakyReLU activation, flattening gives the initial node representation $h_i^{(0)}\in\mathbb R^8$.

| Stage | Tensor dimensions |
|---|---|
| Raw I/Q input | $B\times2\times320$ |
| Symbol grouping | $B\times80\times2\times4$ |
| Batched Conv1D input | $(80B)\times2\times4$ |
| Shared Conv1D output | $(80B)\times4\times2$ |
| Initial graph features | $B\times80\times8$ |
| Message-passing layers | $B\times80\times d$ |
| Linear classification head | $B\times80\times2$ |
| Hard decisions | $B\times80$ |

For the selected R1 configurations, $d=8$ and the number of graph layers is $L=2$.

### 4.2 Temporal graph construction

Define $\mathcal G=(\mathcal V,\mathcal E)$ with $\mathcal V=\{0,\ldots,K-1\}$ and temporal offsets $\mathcal D\subset\mathbb N_{>0}$:

$$
\mathcal E=\{(i,j): |i-j|\in\mathcal D\},\qquad
\mathcal N(i)=\{j:(i,j)\in\mathcal E\}.
$$

The adjacency and degree matrices are

$$
A_{ij}=\mathbf1\{|i-j|\in\mathcal D\},\qquad D_{ii}=\sum_{j=0}^{K-1}A_{ij},\qquad A,D\in\mathbb R^{K\times K}.
$$

The diagonal of $A$ is zero: self-information is processed by a separate trainable transformation. For the unweighted graph, define the row-normalized adjacency $\Gamma=D^{-1}A$ on nonisolated nodes; isolated nodes receive no neighbor messages.

The R1 graph connects each symbol interval to its immediate predecessor and successor:

```text
0 <--> 1 <--> 2 <--> ... <--> 78 <--> 79
```

Two message-passing layers on this graph allow an internal node to access observations up to two hops away. This is a learned observation context, not a proof that the physical GMSK memory is two symbols.

### 4.3 GNN: message, aggregation and update

At layer $\ell$ let $h_i^{(\ell)}\in\mathbb R^{d_\ell}$ be node $i$'s feature vector. The layer separates the self transformation from the messages received from neighboring nodes:

$$
\begin{aligned}
m_{ij}^{(\ell)}&=W_1^{(\ell)}h_j^{(\ell)} &&\text{(message)},\\
u_i^{(\ell)}&=\sum_{j\in\mathcal N(i)}\alpha_{ij}^{(\ell)}m_{ij}^{(\ell)} &&\text{(aggregation)},\\
h_i^{(\ell+1)}&=\sigma\left(W_0^{(\ell)}h_i^{(\ell)}+u_i^{(\ell)}+\beta^{(\ell)}\right)&&\text{(update)}.
\end{aligned}
$$

The trainable parameters and their dimensions are

$$
W_0^{(\ell)},W_1^{(\ell)}\in\mathbb R^{d_{\ell+1}\times d_\ell},\qquad
\beta^{(\ell)}\in\mathbb R^{d_{\ell+1}}.
$$

The uniform GNN uses $\alpha_{ij}=1/|\mathcal N(i)|$ for neighbors and zero elsewhere. The implementation uses LeakyReLU with negative slope 0.01 and represents the shared layer as a dense batched matrix operation. For one frame, stacking row vectors in $H^{(\ell)}\in\mathbb R^{K\times d_\ell}$ gives

$$
H^{(\ell+1)}=\sigma\left(H^{(\ell)}(W_0^{(\ell)})^T+\Gamma H^{(\ell)}(W_1^{(\ell)})^T+\mathbf1_K(\beta^{(\ell)})^T\right).
$$

The result has dimensions $K\times d_{\ell+1}$. In the R1 detector, $H^{(\ell)}\in\mathbb R^{80\times8}$, $\Gamma\in\mathbb R^{80\times80}$ and both $W_0,W_1\in\mathbb R^{8\times8}$ per layer. $W_0$ contains the bias in the PyTorch linear module; $W_1$ is bias-free.

The saved GNN implementation also supports optional fixed edge weights derived from frequency-pulse overlap. For sampled pulse $g[n]$, a temporal separation $r$ may be assigned the normalized autocorrelation

$$
\rho_r=\frac{\sum_n g[n+rS]g[n]}{\sum_n g[n]^2},\qquad
\Gamma_{ij}=\frac{A_{ij}\rho_{|i-j|}}{\sum_v A_{iv}\rho_{|i-v|}},
$$

provided the selected weights are nonnegative and the row sum is positive. This optional physical weighting is distinct from learned attention; the reported uniform R1 GNN does not require it.

### 4.4 GAT: adaptive masked graph attention

The graph-attention model retains $W_0,W_1$ and the local graph topology but replaces uniform aggregation by learned scaled dot-product weights. Queries and keys are

$$
q_i^{(\ell)}=W_Q^{(\ell)}h_i^{(\ell)},\qquad
k_j^{(\ell)}=W_K^{(\ell)}h_j^{(\ell)},
$$

where $W_Q,W_K\in\mathbb R^{d_a\times d_\ell}$ and $q_i,k_j\in\mathbb R^{d_a}$. The attention is masked to the temporal neighborhood:

$$
\alpha_{ij}^{(\ell)}=\frac{\exp((q_i^{(\ell)})^Tk_j^{(\ell)}/\sqrt{d_a})}{\sum_{v\in\mathcal N(i)}\exp((q_i^{(\ell)})^Tk_v^{(\ell)}/\sqrt{d_a})},\quad j\in\mathcal N(i).
$$

All non-neighbor weights are zero and the weights for each nonisolated node sum to one. The values are the transformed neighbor features $W_1h_j$. With $Q=HW_Q^T$ and $K_{\mathrm{key}}=HW_K^T$ (both $K\times d_a$), an equivalent matrix formulation is

$$
\mathcal A(H)=\operatorname{softmax}_{\mathrm{row}}\left(\frac{QK_{\mathrm{key}}^T}{\sqrt{d_a}}+M\right),
$$

where $M_{ij}=0$ on allowed edges and $M_{ij}=-\infty$ otherwise (isolated rows must be handled separately). Replacing $\Gamma$ by $\mathcal A(H)$ in the GNN update produces observation-dependent message aggregation. R1 uses $d_a=d=8$ and two bias-free $8\times8$ query/key projections per layer.

This is a scaled dot-product graph-attention variant, not the original additive-attention GAT formulation.

### 4.5 Classification and parameter count

The shared linear head is

$$
z_i=W_{\mathrm{cls}}h_i^{(L)}+\beta_{\mathrm{cls}},\qquad W_{\mathrm{cls}}\in\mathbb R^{2\times d},\quad\beta_{\mathrm{cls}}\in\mathbb R^2.
$$

The selected GNN and GAT have $d_0=d=d_a=8$, $L=2$. Their exact trainable parameter counts are:

| Component | CNN–GNN | CNN–GAT |
|---|---:|---:|
| Shared CNN: $4(2\cdot3+1)$ | 28 | 28 |
| Two graph layers: $2(2\cdot8^2+8)$ | 272 | 272 |
| Query/key matrices: $2(2\cdot8^2)$ | 0 | 256 |
| Linear head: $2(8+1)$ | 18 | 18 |
| **Total** | **318** | **574** |

The trainable parameter count is independent of frame length and the number of graph edges because the transformations are shared across nodes.

## 5. Optimization, loss and hard decisions

For logits $z_{n,i,c}$, the class probabilities are

$$
p_{n,i,c}=\frac{\exp(z_{n,i,c})}{\sum_{v=0}^{1}\exp(z_{n,i,v})}.
$$

The cross-entropy objective for batch size $B$ and $K$ bits per frame is

$$
\mathcal L(\theta)=-\frac1{BK}\sum_{n=1}^{B}\sum_{i=0}^{K-1}\log p_{n,i,b_{n,i}}.
$$

The optimizer is Adam. The graph implementation initializes trainable convolutional and linear matrices with Xavier uniform initialization and zero biases. Cross-entropy is differentiable with respect to the logits, unlike the hard bit-error count; training uses raw logits, with no explicit softmax before `CrossEntropyLoss`.

```python
# Two-logit detector interface
logits = model(X)                  # [B, K, 2]
loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), bits.long().reshape(-1))
predictions = logits.argmax(dim=-1)  # [B, K]
ber = (predictions.long() ^ bits.long()).float().mean()
```

Common benchmark settings:

| Hyperparameter | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | $10^{-3}$ |
| Batch size | 64 |
| Training budget | 200 epochs |
| Random seed | 42 |
| Checkpoint selection | Lowest validation BER |

## 6. Evaluation and complexity

For $N$ evaluated frames, the bit error rate is

$$
\mathrm{BER}=\frac1{NK}\sum_{n=1}^{N}\sum_{i=0}^{K-1}(b_{n,i}\oplus\widehat b_{n,i}),
$$

where XOR equals one for an incorrect bit and zero otherwise. We also evaluate accuracy, precision, recall and F1-score:

$$
\mathrm{Acc}=1-\mathrm{BER},\quad
\mathrm{Precision}=\frac{TP}{TP+FP},\quad
\mathrm{Recall}=\frac{TP}{TP+FN},\quad
F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}.
$$

Frame-level reliability at a fixed SNR is characterized by the empirical cumulative distribution function of the frame BER:

$$
\mathrm{BER}_n=\frac1K\sum_{i=0}^{K-1}(b_{n,i}\oplus\widehat b_{n,i}),\qquad
\widehat F(x)=\frac1N\sum_{n=1}^N\mathbf1\{\mathrm{BER}_n\le x\}.
$$

Thus $\widehat F(1/80)$ is the fraction of frames with at most one incorrect bit. BER-vs-SNR evaluates average detection quality; the CDF shows the distribution of errors across frames. The final dataset reports SNR, which is not relabeled as $E_b/N_0$ without a documented conversion.

### Computational complexity

For a dense GNN implementation with $K$ nodes, layer dimensions $d_\ell,d_{\ell+1}$ and normalized adjacency $\Gamma$, the principal MAC estimate per layer is

$$
C_{\mathrm{GNN}}^{(\ell)}=2Kd_\ell d_{\ell+1}+K^2d_{\ell+1}.
$$

The first term includes the self and neighbor projections and the second term is dense adjacency multiplication. For the R1 graph, the graph itself is sparse, but the implementation uses dense matrix operations. With sparse aggregation, that second term could instead scale with $|\mathcal E|d_{\ell+1}$.

For the dense dot-product GAT, the two additional projections and attention score matrix add approximately

$$
C_{\mathrm{GAT}}^{(\ell)}-C_{\mathrm{GNN}}^{(\ell)}=2Kd_\ell d_a+K^2d_a.
$$

These are MAC estimates, not complete operation counts: softmax, activations, normalization, graph construction, memory movement and runtime overhead are not fully represented. For each frame, the shared CNN costs 3,840 MACs and the classifier costs 1,280 MACs in the selected configurations. The resulting dense estimates are 128,000 MACs for GNN-R1 and 250,880 for GAT-R1. Measured CPU latency is reported separately.

## 7. Graph ablation study

The research examines graph topology, temporal receptive field, hidden dimension and message-passing depth. The following validation BERs come from the graph ablation recorded in the project report.

| Configuration | Temporal offsets $\mathcal D$ | Depth $L$ | Width $d$ | GNN BER | GAT BER |
|---|---|---:|---:|---:|---:|
| Local | $\{1,2,3\}$ | 2 | 8 | 24.4% | 24.1% |
| Multiscale | $\{1,2,4\}$ | 2 | 8 | 20.6% | 17.8% |
| Long-range | $\{1,2,12\}$ | 2 | 8 | 18.9% | 16.2% |
| **R1** | $\{1\}$ | 2 | 8 | **13.2%** | **10.9%** |
| R6 | $\{1,\ldots,6\}$ | 2 | 8 | 35.2% | 35.4% |
| H16 | $\{1,2,3\}$ | 2 | 16 | 18.5% | 16.2% |
| L3 | $\{1,2,3\}$ | 3 | 8 | 19.9% | 20.4% |

The compact R1 configuration performs best among the investigated graph variants. Increasing connectivity, width or depth did not guarantee improved detection in these experiments.

## 8. Final common TDL evaluation

| Detector | BER ↓ | Cross-entropy ↓ | Parameters ↓ | Model memory (KiB) ↓ | CPU latency (ms/frame) ↓ | MACs/frame ↓ |
|---|---:|---:|---:|---:|---:|---:|
| CNN–GNN (R1) | 13.25% | 0.251 | **318** | **1.24** | 4.46 | **128,000** |
| CNN–GAT (R1) | 10.91% | 0.215 | 574 | 2.24 | 6.12 | 250,880 |
| CNN | 5.48% | 0.102 | 234,881 | 922.57 | **2.79** | 22,430,720 |
| CNN–LSTM | 41.53% | 0.602 | 75,938 | 296.63 | 3.26 | 5,990,400 |
| CNN–BiLSTM | **5.27%** | **0.098** | 212,354 | 830.52 | 7.07 | 16,793,600 |

Results are from the final common 80-bit benchmark (`model_summary(6).csv` in the project records); independence of the evaluation split should be verified before describing these as held-out test results. CPU times depend on the benchmark environment and model memory denotes recorded model storage, not peak runtime memory.

### Main observations

- Graph attention reduces BER by approximately 17.7% relative to the uniform GNN-R1.
- CNN–GAT contains approximately **370 times fewer parameters** and requires approximately **67 times fewer estimated MACs** than CNN–BiLSTM.
- CNN–BiLSTM provides the lowest overall BER, while the CNN achieves the lowest measured CPU latency. Graph receivers offer a different accuracy–complexity trade-off rather than universal superiority.
- At 5 dB SNR, GAT-R1 achieves approximately 1.71–2.23% BER across the four evaluated TDL profiles, compared with 3.59–4.60% for GNN-R1.
- At 10 dB, approximately 74–75% of GAT-R1 frames contain at most one erroneous bit.
- At 30 dB, the observed error floor of approximately 1.25% for four models is explained numerically by errors concentrated at the last two bit positions. The underlying frame-boundary mechanism remains to be verified.

## 9. Implementation and reproducibility

The project uses MATLAB for waveform simulation and dataset generation and Python / PyTorch for neural detection and benchmarking. It includes a shared model interface for model registration/loading, training and evaluation. The graph model blueprint includes `CNNGNN`, `BUILDGRAPH`, `CHECKENV`, `LOADMODEL` and `PREDICT`, with vectorized batched tensor operations.

The main implementation concerns are consistent I/Q layout and bit alignment across detectors, comparable training settings, deterministic seeds where supported, minimum-validation-BER checkpoint selection, and separate measurement of parameters, MACs, model memory and inference latency.

### Limitations and future work

- Verify independence of the final evaluation split and repeat experiments across multiple random seeds.
- Investigate the observed high-SNR errors at the final two bit positions.
- Evaluate the impact of bandwidth–time product, oversampling and observation context.
- Investigate sparse graph operations and CPU optimization to translate smaller MAC estimates into lower measured latency.
- Extend the comparison to temporal convolutional networks, neural state-space models and conventional ML sequence detection / Viterbi receivers, as proposed in the original research brief. These are prospective extensions, not completed models in the reported benchmark.

## References

1. Marwane Rezzouki, *Memory-Aware Neural Architectures for Hard GMSK Detection*, scientific project brief, CentraleSupélec / Université Paris-Saclay, 2026.
2. Y. He, N. Cao, C. Hu and H. Lu, "A CNN-BiLSTM-Based Deep Learning Model for CPM Signal Detection," *Electronics Letters*, vol. 61, 2025. [DOI: 10.1049/ell2.70502](https://doi.org/10.1049/ell2.70502).
3. T. Turletti, *GMSK in a Nutshell*, 1996.

