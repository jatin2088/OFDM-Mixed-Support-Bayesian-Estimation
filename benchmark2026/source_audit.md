# Publication comparator audit
All sources are 2026 Physical Communication primary publisher records unless identified otherwise. The intended comparative question is complex CSI recovery from the same sixteen pilots under unknown civilian co-channel interference, not ranking incompatible published numbers.

| DOI | Publication task | What was verified | Common benchmark action |
|---|---|---|---|
| 10.1016/j.phycom.2026.103186 | Catak et al., QKD-secured federated learning, channel-magnitude CNN | Official code repository linked by article; pinned commit 6581aace27b5f30f25a99290ab2396fb4610facd. Channel notebook exact Conv2d 48/16 filters, 9/5/5 kernels, SELU/Softplus, predicts nonnegative magnitude on time-frequency grids, requires local data.mat; original magnitude problem and federated privacy metric are different. | Centralized 1D complex adaptation retains layer widths/kernels and internal activations, adds complex output and thermal SNR, trained on the common data. |
| 10.1016/j.phycom.2026.103167 | Mata and Boonsrimuang, optimized CNN for zero-padded high-mobility uplink OFDMA | Publisher describes one-/two-dimensional CNN and linear interpolation; training operating-point optimization. No verified author code or matching numerical protocol found. | Declared 1D residual CNN on linearly interpolated complex CSI grid with equal training samples and known SNR. Layer dimensions are ours. |
| 10.1016/j.phycom.2026.103388 | Yu et al., A-DOMP for underwater acoustic OFDM, unknown sparse channel | Publisher describes dynamic multi-atom selection, null-carrier disturbance estimate, noise-adaptive energy-drop stopping. Underwater channel, Doppler and null-carrier measurements differ. | Declared orthogonal-dictionary reduction of its key mechanism using pilot Gram orthogonality, thermal noise variance and validation-selected energy threshold. Not a reproduction of original underwater experiments. |
| 10.1016/j.phycom.2026.103158 | Zhang and Chen, DoA-ISTA-Net for high-mobility massive MIMO-OFDM | 512 subcarriers, DeepMIMO ray-tracing and time-frequency sequence, Mamba-based learned proximal operator. No verified code found in targeted search. | Context only: no valid numerical comparison to quasi-static SISO framed here. |
| 10.1016/j.phycom.2026.103052 | Kim and So, GAN channel estimation for massive MIMO systems | Per-group multiuser generative estimation, collinearity grouping based on channel realizations. | Context only: distinct multi-user geometry and information budget. |
| 10.1016/j.phycom.2026.103219 | Dutta, diffusion CE for doubly dispersive massive MIMO-OFDM | 3GPP EVA doubly-dispersive setup, probabilistic diffusion approach. | Context only: not comparable to a 16-pilot quasi-static single-user task. |
| 10.1016/j.phycom.2026.103091 | Hu, CNN-BiLSTM high-speed railway CSI | Open publication explicitly states data are confidential, inputs include temporal and antenna features. | Context only: no equivalent time/antenna input in proposed SISO task. |

Verified URLs:
- https://www.sciencedirect.com/science/article/pii/S1874490726001953
- https://github.com/ocatak/qkd-fl-wireless-security/blob/6581aace27b5f30f25a99290ab2396fb4610facd/QKD_FL_ChannelEstimation_Pairwise.ipynb
- https://www.sciencedirect.com/science/article/pii/S187449072600176X
- https://www.sciencedirect.com/science/article/pii/S1874490726003976
- https://www.sciencedirect.com/science/article/pii/S1874490726001679
- https://www.sciencedirect.com/science/article/pii/S1874490726000613
- https://www.sciencedirect.com/science/article/pii/S1874490726002284
- https://www.sciencedirect.com/science/article/pii/S187449072600100X

Original channel notebook SHA-256: 16b4835bf4045f72ff74dce63ddd1f87035fe03c6fd21b46be83746579af628d. MIT license included; original source can be retrieved from the pinned upstream URL. Do not present adapted architectures as authors' exact implementations or compare our complex CSI NMSE with their magnitude-only or array/temporal NMSE. The valid claim concerns these actual implementations on a common protocol.
