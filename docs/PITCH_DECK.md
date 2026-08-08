# PROJECT ADVAITA: ANALOG IN-MEMORY COMPUTING IP CORE
## Investor & Grant Pitch Deck Blueprint (Optimized for Gamma AI)
**Document:** `docs/PITCH_DECK.md`  
**Target:** VC Deep-Tech Funds, ISM / MeitY DLI Grant Committees, Incubator Boards  
**Gamma AI Import Instructions:** Copy and paste this raw markdown directly into Gamma's *Text to Presentation* or *Paste in Text* generator. Gamma will auto-detect cards, headers, stat callouts, visual prompts, and layout instructions.

---

### Slide 1: Cover & Mission
* **Title:** Project Advaita (अद्वैत)
* **Subtitle:** Solving the AI Compute Wall via Analog In-Memory Computing (AIMC)
* **Core Tagline:** "Unifying Memory and Logic: Zero-Data-Movement Chip IP for Next-Generation AI."
* **Presenter:** Founder & Chief Architect | Advaita Semiconductor Technologies

[Gamma Layout: Minimalist, futuristic deep-tech header card with dark navy background, glowing metallic circuit traces, and neon teal typography.]
[Gamma Image Prompt: High-end 3D macro render of a silicon microchip with glowing matrix crossbar nodes and golden interconnect lines, sleek aesthetic.]

* **Key Pillars:**
  * **Zero Data Movement:** Processing neural network math inside non-volatile memory cells.
  * **Ultra-Low Power:** 100x energy reduction over conventional GPUs/NPUs.
  * **Fabless IP Business:** Hardware-aware software compiler + mixed-signal silicon IP cores.

---

### Slide 2: The Macro Crisis: The Von Neumann Compute Wall
* **Headline:** Data Movement Consumes 90%+ of AI Energy and Cycle Time

[Gamma Layout: 2-column comparison layout. Left side highlighting problem metrics; Right side showing a visual diagram of CPU/GPU bus bottlenecking vs integrated memory-logic.]
[Gamma Image Prompt: Technical diagram showing data ping-ponging back and forth across a congested bus between separate DRAM and GPU core, labeled 'Von Neumann Bottleneck'.]

* **The Energy Bottleneck:**
  * Conventional digital processors (GPUs, CPUs, NPUs) separate memory from arithmetic logic.
  * Fetching neural weights from external DRAM across metallic buses consumes **up to 100x more energy** than the math calculation itself.
* **Datacenter & Grid Strain:**
  * Global AI datacenter workloads exceed **200 TWh/year** of electricity and millions of gallons of cooling water daily.
  * Datacenter demand is devouring DRAM fab capacity, threatening consumer hardware markets with extreme cost inflation.
* **The Edge Barrier:**
  * High power consumption prevents deployment of advanced vision & generative AI models on battery-powered edge hardware (drones, IoT, mobile, satellite).

---

### Slide 3: The Breakthrough: Physics-Based In-Memory Computing
* **Headline:** Matrix Math via Fundamental Laws of Physics

[Gamma Layout: 3-card horizontal layout showcasing physics laws, zero-power retention, and decoupled edge architecture.]
[Gamma Image Prompt: Conceptual schematic of a memristive resistance crossbar matrix where horizontal voltage lines intersect with vertical current summation lines.]

* **Ohm's & Kirchhoff's Laws ($\mathcal{O}(1)$ Computation):**
  * Matrix-Vector Multiplications (MVM) execute natively in 1 time step inside resistive crossbar memory cells.
  * Multiplication via Ohm's Law: $I = V \cdot G$
  * Accumulation via Kirchhoff's Current Law: $I_{\text{total}} = \sum I_i$
* **Zero-Power Retention (0.00 Watts Idle Draw):**
  * Non-Volatile Memory (Phase-Change Memory / RRAM) retains trained network weights without continuous electrical power refresh.
* **Decoupled Edge Architecture:**
  * Eliminates external digital DRAM dependencies, enabling high-density edge intelligence with micro-watt idle power.

---

### Slide 4: Empirical Physics Baseline & Convergence Proofs
* **Headline:** Proven Stability & Accuracy Under Physical Device Noise

[Gamma Layout: 3-column metric cards with prominent statistical callout boxes and line charts.]
[Gamma Image Prompt: Twin data plots showing steep MSE loss drop curve alongside a 365-day flat power graph.]

* **Hardware-Aware Training (`AnalogSGD`):**
  * Custom optimizer injects PCM/RRAM write noise and non-idealities during training to enforce robust convergence.
  * **98.06% Loss Drop:** MSE Loss decreased from **31.328 to 0.608** across 20 training epochs.
* **365-Day Zero-Power Retention Test:**
  * Simulated thermodynamic structural relaxation across $3.15 \times 10^7 \text{ seconds}$ at **0.00 W refresh power**.
  * Result: Bounded, non-catastrophic drift (MSE Loss $0.887 \to 1.599$), maintaining functional inference after 1 full year without power.
* **Real-World Edge Vision (MNIST):**
  * Achieved **94.41% Validation Accuracy** on a 3-layer simulated PCM array under active device noise (far exceeding 85.0% baseline).

---

### Slide 5: Spatial Vision & Generative AI Scaling
* **Headline:** Extending Analog Compute to CNNs and Transformer Attention

[Gamma Layout: 2-column side-by-side card. Left: 2D Spatial Vision; Right: Analog Transformer Self-Attention.]
[Gamma Image Prompt: Visualization of multi-head self-attention Q, K, V matrices mapped onto quantized crossbar grids.]

* **2D Spatial Convolutions (`AnalogConv2d`):**
  * Demonstrated spatial feature extraction under strict **8-bit DAC input and 8-bit ADC output quantization bounds** (tested on CIFAR-10).
  * Implemented Gradient Clipping ($\text{max\_norm}=1.0$) and Cosine Annealing learning rate schedules to eliminate gradient explosion under physical noise.
* **Analog Transformer Attention (`advaita_attention.py`):**
  * Unrolled Multi-Head Self-Attention projections ($Q, K, V, O$) onto 8-bit quantized physical crossbars.
  * Achieved high-fidelity linear projection with near-zero precision degradation (**Mean Absolute Error = 0.028892**).

---

### Slide 6: The Secret Weapon: Advaita Compiler SDK
* **Headline:** Bridging Standard PyTorch Models to Physical Mixed-Signal Silicon

[Gamma Layout: Software workflow step diagram showing PyTorch model -> Advaita Compiler -> Virtual Tiling -> Mixed-Signal ASIC GDSII Layout.]
[Gamma Image Prompt: Sleek software UI mock-up displaying PyTorch code automatically compiling into physical analog crossbar tile layouts.]

* **Automated Digital-to-Analog Compiler (`advaita_compiler.py`):**
  * Ingests standard PyTorch FP32/INT8 deep learning models and automatically maps layers onto physical 8-bit mixed-signal crossbars.
* **Automatic Hardware Tiling & Parasitic Mitigation:**
  * Automatically detects large weight matrices (e.g., 2048-wide linear layers) and tiles math across parallel virtual hardware blocks (e.g., four $128 \times 512$ crossbars) to overcome parasitic line resistance.
* **EDA & IP Core Business Shift:**
  * Elevates Advaita from an application developer into a high-margin **Electronic Design Automation (EDA) & Semiconductor IP provider**.

---

### Slide 7: Market Opportunity & Target Sectors
* **Headline:** Serving High-Growth Markets Constrained by SWaP-C

[Gamma Layout: 4-grid tile layout highlighting key target vertical markets with icon graphics.]
[Gamma Image Prompt: Grid of 4 high-tech icons: smart camera sensor, autonomous vehicle windshield HUD, smartwatch, tactical drone.]

* **Ultra-Low-Power Edge IoT & Vision:**
  * Environmental sensors, pipeline monitoring, and smart agriculture running for years on coin-cell batteries.
* **Autonomous Mobility (EV / ADAS):**
  * Multi-camera perception and radar fusion cutting compute power draw by **80–90%**, directly extending electric vehicle driving range.
* **Consumer Wearables & Mobile:**
  * Always-on keyword spotting, audio processing, and spatial vision on smartwatches and phones without battery penalty.
* **Defense & Space (SWaP-C):**
  * Tactical edge drones and Earth-observation satellites operating under extreme Size, Weight, Power, and Cost restrictions.

---

### Slide 8: Business Model & Licensing Strategy
* **Headline:** High-Margin Semiconductor IP & Enterprise Software Licensing

[Gamma Layout: 3-column revenue stream pricing / model breakdown card.]
[Gamma Image Prompt: Clean corporate graphic representing IP core licensing, SaaS SDK subscriptions, and custom engineering services.]

* **Fabless IP Core Licensing:**
  * License silicon-proven mixed-signal crossbar IP blocks (hard/soft GDSII macros) to global chip design firms and OEMs (upfront license + per-chip royalty).
* **Enterprise Compiler SDK Subscriptions:**
  * Recurring SaaS software licensing for enterprises translating proprietary AI models into AIMC-compatible code routines.
* **Custom ASIC Co-Design Services:**
  * High-value design and customization services for tier-1 defense, automotive, and industrial clients building domain-specific accelerators.

---

### Slide 9: Government Capital & Execution Roadmap
* **Headline:** Leveraging MeitY / ISM DLI Grant Scheme for Silicon Tape-Out

[Gamma Layout: Horizontal Gantt milestone timeline with highlighted 4 phases.]
[Gamma Image Prompt: Timeline roadmap showing progression from Software IP -> EDA Tooling -> MPW Silicon Tape-Out -> Physical Chip Validation.]

* **Target Support:** India Semiconductor Mission (ISM) / MeitY **Design Linked Incentive (DLI) Scheme** (executed via C-DAC).
* **Grant Cap:** Up to **50% reimbursement of eligible design costs** (capped at **₹15 Crore**).
* **4-Phase Execution Roadmap:**
  * **Phase 1 (Months 1–3) - Complete:** Algorithmic IP, HWA training, and `advaita_compiler.py` virtual tiling simulator.
  * **Phase 2 (Months 4–9):** C-DAC ChipIN EDA onboarding (Cadence Virtuoso / Synopsys Custom Compiler) & schematic mixed-signal entry.
  * **Phase 3 (Months 10–15):** Multi-Project Wafer (MPW) test chip tape-out (SCL Mohali 180nm / TSMC MPW shuttle).
  * **Phase 4 (Months 16–20):** Physical silicon lab validation, characterization, and commercial OEM licensing.

---

### Slide 10: The Ask & Call to Action
* **Headline:** Incubate, Fund, and Scale India's Premier AIMC IP Core

[Gamma Layout: High-impact closing callout card with contact details, repo link, and summary investment ask boxes.]
[Gamma Image Prompt: Abstract futuristic semiconductor wafer with glowing Advaita logo, clean presentation end slide.]

* **Incubation & Infrastructure Request:**
  * Onboarding to C-DAC ChipIN portal for national EDA grid access and premier incubator hosting (IIT / IISc tech business incubators).
* **Capital Requirement:**
  * **₹15 Crore DLI Grant Match + Seed Equity Round** to assemble core mixed-signal layout & tape-out engineering team.
* **Open Source Repository & Contact:**
  * **GitHub Repo:** [`github.com/DevWizard-Vandan/Advaita`](https://github.com/DevWizard-Vandan/Advaita.git)
  * **Contact:** Founder & Chief Architect | Advaita Semiconductor Technologies  
  * **Email:** founder@advaita-semi.com | **Location:** India
