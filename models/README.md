# Model weights

`rgb_base16.pt` is a tensor-only export of the trained V05 RGB checkpoint (16 base channels, two downsampling stages, 164,929 trainable parameters). Input: two co-registered RGB tensors scaled by 255 into [0,1]; output: one change logit per pixel. Use the model through `tailtap_cd.load_model`.

For multispectral inputs, train `CertTinyCDNet(in_channels=13, base=16, depth=3)` with your chosen band order and scaling, then save the resulting checkpoint. Model weights do not establish a guarantee of accuracy or suitability for a new dataset. Obtain pixelwise certificates by running the verifier with your application-specific perturbation set.
