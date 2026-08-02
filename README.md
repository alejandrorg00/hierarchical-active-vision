# Hierarchical Active Vision

Bio-inspired active vision with hierarchical bottom-up and top-down oculomotor control, RGB-DVS foveation, and action-predictive contrastive learning for continual object recognition.

This repository implements a compact offline pipeline for studying object perception through active vision. The pipeline transforms a static 3D object into a temporally structured visual experience by simulating small fixational camera movements, converting the resulting RGB sequence into events, and extracting salient regions of interest through a proto-object attention mechanism.

The broader model extends this bottom-up sensorimotor pipeline with **action-predictive contrastive learning through time (AP-CLTT)**. During an initial exploratory stage, proto-object attention generates eye movements and the corresponding foveated visual transitions. AP-CLTT then learns to predict the latent consequences of candidate eye movements. Once trained, these predictions provide a top-down signal for selecting actions expected to reduce uncertainty about the observed object.

The complete system therefore progresses from non-learned sensory exploration to learned predictive control:

$$
\text{3D object}
\longrightarrow
\text{fixational motion}
\longrightarrow
\text{events}
\longrightarrow
\text{bottom-up attention}
\longrightarrow
\text{sensorimotor learning}
\longrightarrow
\text{top-down action selection}.
$$

## Pipeline

The pipeline comprises six stages.

### 1. Load and render a 3D object

A `.blend` object is imported into a simple Blender scene. The object is centred, scaled, illuminated, and viewed by a camera fixating the object.

### 2. Simulate drift-like fixational eye movements

The camera undergoes small accumulated pan and tilt perturbations. In biological vision, fixational eye movements include drift, tremor, and microsaccades. In the current implementation, only a drift-like component is included, modelled as a Gaussian random walk in the camera's local pan and tilt axes.

The current implementation does not include discrete microsaccadic jumps or tremor.

### 3. Convert RGB frames into events

The rendered RGB sequence is passed through the IEBCS event-camera simulator. This produces an event stream encoding temporal luminance changes caused by the small camera movements.

### 4. Compute proto-object attention

Events are accumulated over short temporal windows. Each event frame is processed with a multiscale centre-surround saliency operator. Let $S_t(x,y)$ denote the normalised saliency map at time $t$. It is converted into a spatial probability distribution using a temperature-weighted softmax:

$$
p_t(x,y)
=
\frac{
\exp\left(\beta S_t(x,y)\right)
}{
\sum_{x',y'}
\exp\left(\beta S_t(x',y')\right)
}.
$$

The inverse-temperature parameter $\beta>0$ controls the precision of bottom-up sampling. Larger $\beta$ values produce sharper and more deterministic attentional selections, whereas smaller $\beta$ values produce broader and more exploratory sampling.

### 5. Extract ROIs and saccadic displacements

A sampled attentional location defines the next fixation $r_{t+1}=(u_{t+1},v_{t+1})$ and a corresponding foveated region of interest. Consecutive fixation locations define a relative eye movement

$$
a_{t,t+1}
=
(\Delta u_{t,t+1},\Delta v_{t,t+1})
=
r_{t+1}-r_t.
$$

The resulting action sequence provides a compact sensorimotor description of how the system explores the object.

### 6. Build event-based sensorimotor learning pairs

The foveated observations are paired with the corresponding relative eye movements to form transitions of the form

$$
\left(x_t,a_{t,t+1},x_{t+1}\right).
$$

These transitions can be used for downstream sensorimotor learning. In the full model, they train AP-CLTT to predict how the latent visual representation will change after a candidate movement. The static object is therefore transformed into an active event-based experience in which each foveation is linked to the movement that generates the next visual sample.

## Full model architecture

The offline pipeline provides the visual observations, attentional samples, and relative actions required by the hierarchical active-vision model described below.

Vision is an active process. Biological visual systems do not perceive the environment as a sequence of complete, static images. Instead, they actively sample visual scenes through several classes of eye movement, including:

- **Fixational eye movements**, such as microsaccades, ocular drift, and tremor.
- **Saccadic eye movements**, which rapidly relocate the high-resolution region of the visual field.

Consequently, biological agents do not process objects in the same way as conventional computer-vision systems that receive the entire image at once. Rather, they sequentially scan the visual environment. Related active-sensing strategies are also observed in animals without foveated eyes. For example, insects can actively reposition their head or body to change the visual information available to their sensory system.

Our central hypothesis is that active visual sampling supports the self-supervised acquisition of structured visual representations. In particular, sensorimotor experience may allow an agent to learn both:

1. **Where relevant sensory activity is occurring.**
2. **Where it should look next to improve or confirm its internal representation of an object.**

We investigate this hypothesis using an **action-predictive contrastive learning through time** model, referred to as **AP-CLTT**. The objective is to provide a proof-of-concept active-vision architecture that can subsequently be deployed in a simulated robotic environment.

The system develops hierarchically. Initially, visual behaviour is controlled by a non-learned **bottom-up controller**. This controller uses proto-object attention to detect regions containing sensory activity and generates relative eye movements towards those regions. The resulting sensorimotor transitions provide the experience required to train AP-CLTT.

Once AP-CLTT has learned to predict the consequences of candidate eye movements, its predictions can be reused as a learned **top-down control signal**. The top-down mechanism does not generate arbitrary actions independently of the sensory system. Instead, it evaluates a set of actions proposed by the bottom-up controller and estimates which candidate is expected to produce the most informative future representation.

The complete architecture therefore implements two consecutive stages:

$$
\text{bottom-up candidate generation}
\;\longrightarrow\;
\text{top-down candidate selection}.
$$

---

### 1. Foveated perceptual system

Let the complete visual scene be denoted by $\mathcal{I}$. At time $t$, the agent fixates a location $r_t=(u_t,v_t)$, expressed in global scene coordinates. A foveation operator $\mathcal{F}$ extracts the local retinal observation centred at $r_t$:

$$
x_t
=
\operatorname{ROI}_t
=
\mathcal{F}(\mathcal{I},r_t).
$$

The perceptual sequence $x_1,x_2,\ldots,x_T$ therefore depends on the corresponding fixation sequence $r_1,r_2,\ldots,r_T$. An eye movement is represented as the relative displacement $a_{t,t+1}=(\Delta u_{t,t+1},\Delta v_{t,t+1})$, which updates the global fixation position according to

$$
r_{t+1}
=
r_t+a_{t,t+1}.
$$

Thus, the action specifies a displacement relative to the current fixation rather than an absolute position in the scene.

---

### 2. Hierarchical attention mechanism

#### 2.1 Bottom-up candidate generation

At time $t$, the simulator computes a proto-object saliency map $S_{\mathrm{BU},t}(u,v)$, which reflects locally available sensory evidence. Depending on the implementation, this map may integrate cues such as event activity, luminance or contrast discontinuities, motion, and orientation-selective responses.

Candidate fixation locations are restricted to a valid spatial domain $\Omega_t^{\mathrm{valid}}$, which may exclude positions outside the scene, locations incompatible with the foveal crop, or regions that do not satisfy the object-support constraints imposed by the simulator.

The saliency map is transformed into a probability distribution over valid target locations:

$$
\pi_{\mathrm{BU},t}(u,v)
=
\frac{
\exp\left[
\beta\,\widetilde{S}_{\mathrm{BU},t}(u,v)
\right]
}{
\displaystyle
\sum_{(u',v')\in\Omega_t^{\mathrm{valid}}}
\exp\left[
\beta\,\widetilde{S}_{\mathrm{BU},t}(u',v')
\right]
},
$$

where $\widetilde{S}_{\mathrm{BU},t}$ denotes a suitably normalised saliency map and $\beta>0$ is the bottom-up inverse-temperature or gain parameter.

A set of $K$ candidate target locations is sampled from this distribution:

$$
\left\{
r_{t+1}^{(1)},
\ldots,
r_{t+1}^{(K)}
\right\}
\sim
\pi_{\mathrm{BU},t}.
$$

Sampling can be performed without replacement and with a minimum spatial separation between candidates to prevent multiple samples from collapsing onto the same saliency peak.

Each target location defines a relative candidate eye movement:

$$
a_{t,t+1}^{(k)}
=
r_{t+1}^{(k)}-r_t.
$$

The resulting bottom-up candidate set is

$$
\mathcal{A}_{t,t+1}^{\mathrm{BU}}
=
\left\{
a_{t,t+1}^{(1)},
\ldots,
a_{t,t+1}^{(K)}
\right\}.
$$

The parameter $\beta$ controls the exploration--exploitation regime of the bottom-up proposal mechanism.

When $\beta$ is small, with $\beta\rightarrow 0$, the proposal distribution approaches a uniform distribution over the valid spatial domain:

$$
\pi_{\mathrm{BU},t}(u,v)
\rightarrow
\frac{1}{
\left|\Omega_t^{\mathrm{valid}}\right|
}.
$$

The candidate set is therefore spatially diverse and supports exploratory visual sampling.

When $\beta$ is large, with $\beta\gg 1$, the proposal distribution becomes concentrated around the strongest maxima of the bottom-up saliency map:

$$
\pi_{\mathrm{BU},t}(u,v)
\rightarrow
\delta\left[
(u,v)
\in
\operatorname*{arg\,max}_{(u',v')}
\widetilde{S}_{\mathrm{BU},t}(u',v')
\right].
$$

The controller therefore increasingly exploits locations containing strong immediate sensory evidence.

Importantly, $\beta$ controls the distribution from which candidate actions are generated. It does not determine the final selection among those candidates once top-down control is available.

---

#### 2.2 Learning action-conditioned visual dynamics

During bottom-up exploration, the agent observes transitions of the form $(x_t,a_{t,t+1},x_{t+1})$. The current foveated observation is encoded as

$$
h_t
=
f_\theta(x_t),
$$

and the executed eye movement is encoded as

$$
e_{t,t+1}
=
g_\phi(a_{t,t+1}).
$$

An action-conditioned predictor estimates the latent representation expected after executing the action:

$$
\widehat{z}_{t+1}
=
q_\psi
\left(
h_t,e_{t,t+1}
\right).
$$

The corresponding target representation is obtained by encoding the observation that was actually encountered after the eye movement:

$$
z_{t+1}
=
p_\omega
\left(
f_\theta(x_{t+1})
\right),
$$

where $p_\omega$ denotes the target projection head.

In the current AP-CLTT implementation, the action-conditioned predictor is trained using a contrastive latent-transition objective. For a batch of $B$ transitions, the predictive loss can be written as

$$
\mathcal{L}_{\mathrm{pred}}
=
-
\frac{1}{B}
\sum_{i=1}^{B}
\log
\frac{
\exp\left[
\operatorname{sim}
\left(
\widehat{z}_{t+1}^{(i)},
z_{t+1}^{(i)}
\right)/\tau
\right]
}{
\displaystyle
\sum_{j=1}^{B}
\exp\left[
\operatorname{sim}
\left(
\widehat{z}_{t+1}^{(i)},
z_{t+1}^{(j)}
\right)/\tau
\right]
}.
$$

Here, $\operatorname{sim}(\cdot,\cdot)$ is typically cosine similarity and $\tau$ is the contrastive temperature.

The current model also includes an auxiliary SimCLR representation-learning objective. Its complete training objective is therefore

$$
\mathcal{L}_{\mathrm{AP\text{-}CLTT}}
=
\lambda_{\mathrm{SSL}}
\mathcal{L}_{\mathrm{SimCLR}}
+
\lambda_{\mathrm{pred}}
\mathcal{L}_{\mathrm{pred}}.
$$

This formulation makes the model predictive in its computational function and contrastive in its learning objective. More precisely, AP-CLTT is an action-conditioned latent predictor trained using a contrastive transition loss.

---

#### 2.3 Top-down candidate evaluation

Once AP-CLTT has been trained, it can evaluate the expected consequences of the $K$ actions generated by the bottom-up controller.

The current observation is encoded once as $h_t=f_\theta(x_t)$. For each candidate action $a_{t,t+1}^{(k)}\in\mathcal{A}_{t,t+1}^{\mathrm{BU}}$, the model predicts a possible future latent representation:

$$
\widehat{z}_{t+1}^{(k)}
=
q_\psi
\left(
h_t,
g_\phi
\left(
a_{t,t+1}^{(k)}
\right)
\right).
$$

All $K$ candidate predictions can be evaluated in parallel by repeating $h_t$ across the candidate dimension.

A classifier or linear probe $C_\omega$, trained on the predictive latent space, maps each predicted latent representation to class logits:

$$
\ell_{t+1}^{(k)}
=
C_\omega
\left(
\widehat{z}_{t+1}^{(k)}
\right).
$$

The predicted class distribution is then

$$
\widehat{p}_{t+1}^{(k)}(y)
=
\operatorname{softmax}_y
\left[
\ell_{t+1}^{(k)}
\right].
$$

The uncertainty associated with candidate $k$ is quantified using predictive entropy:

$$
\widehat{H}_{t+1}^{(k)}
=
-
\sum_y
\widehat{p}_{t+1}^{(k)}(y)
\log
\widehat{p}_{t+1}^{(k)}(y).
$$

The current observation similarly produces

$$
p_t(y)
=
\operatorname{softmax}_y
\left[
C_\omega(h_t)
\right],
$$

with current uncertainty

$$
H_t
=
-
\sum_y
p_t(y)\log p_t(y).
$$

The learned top-down value of candidate action $k$ is defined as its predicted reduction in object-class uncertainty:

$$
T_{t,t+1}^{(k)}
=
H_t
-
\widehat{H}_{t+1}^{(k)}.
$$

A positive value $T_{t,t+1}^{(k)}>0$ indicates that the candidate is predicted to reduce uncertainty relative to the current fixation.

Because $H_t$ is identical for all candidates evaluated at time $t$, ranking candidates by information gain is equivalent to ranking them by negative predicted future entropy:

$$
\operatorname*{arg\,max}_k
T_{t,t+1}^{(k)}
=
\operatorname*{arg\,min}_k
\widehat{H}_{t+1}^{(k)}.
$$

The information-gain formulation is nevertheless preferable because it explicitly expresses the computational objective of the top-down controller.

---

#### 2.4 Top-down normalised selection

The predicted information values are converted into a probability distribution over the bottom-up candidate set:

$$
\pi_{\mathrm{TD},t}
\left(
k
\mid
\mathcal{A}_{t,t+1}^{\mathrm{BU}}
\right)
=
\frac{
\exp\left[
\alpha\,
\widetilde{T}_{t,t+1}^{(k)}
\right]
}{
\displaystyle
\sum_{j=1}^{K}
\exp\left[
\alpha\,
\widetilde{T}_{t,t+1}^{(j)}
\right]
},
$$

where $\widetilde{T}_{t,t+1}^{(k)}$ denotes the information values after normalisation within the current candidate set and $\alpha>0$ is the top-down inverse-temperature or gain parameter.

The selected candidate index is sampled according to

$$
k_t
\sim
\pi_{\mathrm{TD},t}
\left(
k
\mid
\mathcal{A}_{t,t+1}^{\mathrm{BU}}
\right),
$$

and the corresponding action is executed:

$$
a_{t,t+1}
=
a_{t,t+1}^{(k_t)}.
$$

When $\alpha$ is small, with $\alpha\rightarrow 0$, the second-stage distribution approaches a uniform distribution over the $K$ bottom-up candidates:

$$
\pi_{\mathrm{TD},t}(k)
\rightarrow
\frac{1}{K}.
$$

The top-down values then exert little influence over the final choice. However, the resulting behaviour is not globally random because the candidate set has already been generated from the bottom-up distribution $\pi_{\mathrm{BU},t}$. The controller therefore preserves the bottom-up sampling regime.

When $\alpha$ is large, with $\alpha\gg 1$, the final distribution becomes concentrated around the candidate with the largest predicted information gain:

$$
\pi_{\mathrm{TD},t}(k)
\rightarrow
\delta
\left[
k
=
\operatorname*{arg\,max}_j
T_{t,t+1}^{(j)}
\right].
$$

The system therefore increasingly relies on the learned predictive model to select among the sensory candidates proposed by the bottom-up controller.

Crucially, the bottom-up saliency score is not added again during the second selection stage. Its influence is already expressed through the composition of the candidate set. The two stages consequently perform different computational operations:

$$
\beta:
\quad
\text{which actions are proposed},
$$

$$
\alpha:
\quad
\text{which proposed action is selected}.
$$

---

### 3. Hierarchical two-gain interpretation

The architecture contains two sequential gain parameters that regulate two distinct competitions.

#### Bottom-up gain

$$
\boxed{
\beta:
\text{spatial exploration}
\longleftrightarrow
\text{bottom-up sensory exploitation}
}
$$

The parameter $\beta$ controls the precision of the proposal distribution. Low values produce broad sampling over the valid scene or object support, whereas high values focus candidate generation on regions with strong immediate sensory evidence.

#### Top-down gain

$$
\boxed{
\alpha:
\text{bottom-up-preserving selection}
\longleftrightarrow
\text{top-down predictive selection}
}
$$

The parameter $\alpha$ controls the precision with which learned predictions select among the bottom-up candidates. Low values preserve a diffuse choice among the proposed actions, whereas high values favour candidates predicted to maximally improve the internal object representation.

The complete policy can therefore be summarised as

$$
\boxed{
\pi_{\mathrm{BU},t}(r)
=
\operatorname{softmax}_r
\left[
\beta\,
\widetilde{S}_{\mathrm{BU},t}(r)
\right]
}
$$

followed by

$$
\boxed{
\pi_{\mathrm{TD},t}
\left(
k
\mid
\mathcal{A}_{t,t+1}^{\mathrm{BU}}
\right)
=
\operatorname{softmax}_k
\left[
\alpha\,
\widetilde{T}_{t,t+1}^{(k)}
\right].
}
$$

This constitutes a hierarchical two-gain attention mechanism rather than an additive combination of bottom-up and top-down maps.

---

### 4. Neuromodulatory interpretation

The proposed neuromodulatory mapping should be understood as a computational hypothesis rather than as a one-to-one identification between neurotransmitter concentration and model parameters. Neuromodulatory effects depend on receptor subtype, neural circuit, cortical layer, temporal regime, and behavioural context.

#### 4.1 Acetylcholine and noradrenaline as regulators of $\beta$

We hypothesise that the bottom-up gain $\beta$ is jointly regulated by acetylcholine and noradrenaline.

Acetylcholine is associated with the modulation of sensory processing and sensory precision. Within the present model, cholinergic modulation can therefore be interpreted as regulating the strength or reliability assigned to the immediate sensory evidence represented by the proto-object saliency map.

Noradrenaline is associated with adaptive changes in behavioural engagement and exploration--exploitation state. However, the relevant distinction is not simply low versus high noradrenaline concentration. Instead, different tonic and phasic modes of locus-coeruleus activity may alter whether the system broadly explores the environment or remains strongly engaged with currently salient sensory evidence.

Thus, acetylcholine and noradrenaline jointly regulate the transition between exploratory visual sampling and focused bottom-up candidate generation.

#### 4.2 Dopamine as a regulator of $\alpha$

We hypothesise that dopamine regulates the top-down gain $\alpha$. Dopaminergic modulation can be interpreted as controlling the precision assigned to learned action values or predictions. In the present architecture, increasing $\alpha$ causes the system to rely more strongly on the ranking provided by the action-conditioned predictive model.

### 5. Developmental interpretation

The proposed architecture describes a progression from non-learned sensory control to learned predictive control.

#### Stage 1: bottom-up exploration

Before the predictive model has been trained, behaviour is generated entirely through $\pi_{\mathrm{BU},t}(r;\beta)$. The agent explores the object or scene while remaining biased towards locations containing sensory activity.

#### Stage 2: action-conditioned representation learning

The bottom-up controller generates sensorimotor transitions $(x_t,a_{t,t+1},x_{t+1})$, which are used to train AP-CLTT to predict the latent consequences of relative eye movements.

#### Stage 3: top-down predictive selection

Once the predictive representation has become sufficiently informative, the model evaluates the candidate actions generated by the bottom-up system and selects among them according to

$$
\pi_{\mathrm{TD},t}
\left(
k
\mid
\mathcal{A}_{t,t+1}^{\mathrm{BU}};
\alpha
\right).
$$

The bottom-up system therefore provides both:

1. the initial behavioural controller required before learning; and
2. the candidate action space within which learned top-down selection operates.

The learned system does not replace bottom-up attention. Instead, it develops hierarchically on top of it:

$$
\boxed{
\text{exploration}
\xrightarrow[\mathrm{ACh/NA}]{\beta}
\text{bottom-up candidate generation}
\xrightarrow[\mathrm{DA}]{\alpha}
\text{top-down predictive selection}.
}
$$

This provides a computational account of how active sensorimotor exploration could initially support self-supervised representation learning and subsequently give rise to learned top-down control of visual sampling.


## Repository structure

```text
hierarchical-active-vision/
├── hierarchical_active_vision.ipynb
├── data/
│   ├── airplane_010.blend
│   └── renders/
├── src/
│   ├── scene/
│   │   ├── blender_scene.py
│   │   ├── camera_motion.py
│   │   └── render_offline.py
│   ├── IEBCS/
│   │   └── event camera simulation code
│   └── attention/
│       ├── attention.py
│       └── foveation.py
└── README.md
```

## Requirements

The project assumes that Blender's Python API, `bpy`, is available inside the active Python environment. Typical dependencies include:

```text
bpy
numpy
opencv-python
matplotlib
imageio
Pillow
torch
```

The Blender rendering stage must run in an environment in which `bpy` is correctly installed and compatible with the active Python version. Model training additionally requires a PyTorch-compatible environment.

## Citations

- D’Angelo, G., Clerico, V., Bartolozzi, C., Hoffmann, M., Furlong, P. M., & Hadjiivanov, A. (2025). Wandering around: A bioinspired approach to visual attention through object motion sensitivity. *arXiv preprint arXiv:2502.06747*. doi:10.48550/arXiv.2502.06747.

- Aubret, A., Teulière, C., & Triesch, J. (2024). Self-supervised visual learning from interactions with objects. In *Computer Vision—ECCV 2024* (pp. 54–71). Springer. doi:10.1007/978-3-031-73226-3_4.

- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. In *Proceedings of the 37th International Conference on Machine Learning* (pp. 1597–1607).

- Herrero, J. L., Roberts, M. J., Delicato, L. S., Gieselmann, M. A., Dayan, P., & Thiele, A. (2008). Acetylcholine contributes through muscarinic receptors to attentional modulation in V1. *Nature, 454*, 1110–1114. doi:10.1038/nature07141.

- Aston-Jones, G., & Cohen, J. D. (2005). An integrative theory of locus coeruleus–norepinephrine function: Adaptive gain and optimal performance. *Annual Review of Neuroscience, 28*, 403–450. doi:10.1146/annurev.neuro.28.061604.135709.

- Noudoost, B., & Moore, T. (2011). Control of visual cortical signals by prefrontal dopamine. *Nature, 474*, 372–375. doi:10.1038/nature09995.

- Soltani, A., Noudoost, B., & Moore, T. (2013). Dissociable dopaminergic control of saccadic target selection and its implications for reward modulation. *Proceedings of the National Academy of Sciences, 110*, 3579–3584. doi:10.1073/pnas.1221236110.

- Thiele, A., & Bellgrove, M. A. (2018). Neuromodulation of attention. *Neuron, 97*(4), 769–785. doi:10.1016/j.neuron.2018.01.008.
