# Portrait signers

Maya and Arun are original adult characters exported as binary glTF with
[VRM Avatar Maker](https://github.com/ffunch/vrm-avatar-maker/tree/1435345c66da752e0e7a3b6cbae2c09bb1766c98).
The browser loads the selected model locally with the existing Three.js GLTFLoader.
No hosted avatar service, login or camera is needed for text playback.

The editor lists its [MakeHuman and MPFB community assets](https://github.com/ffunch/vrm-avatar-maker/blob/1435345c66da752e0e7a3b6cbae2c09bb1766c98/ASSETS.md)
under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
The MakeHuman team provided the base human, facial features, skin and eye
textures, braid and short hair. MRT provided the sweater and trousers.
The characters use different body proportions, skin blends, hair colours
and facial styling. The separate WebXR hands retain their
[existing license](LICENSE-webxr-input-profiles.md).

## Integration

- `maya.glb` uses the braid01 hairstyle and `arun.glb` uses short01 and a painted beard.
  Both use toigo_fisherman_sweater and toigo_wool_pants.
- The portrait rig assumes an unrotated T-pose with arms along the X axis.
  It hides the stock hands and solves shoulder and elbow rotations from
  the existing wrist positions. The WebXR meshes keep the original finger
  landmarks. The wrist mesh bends into the cuff and resets in hands-only mode.
- Facial movement is decorative. It conveys no ISL grammar. Contact targets
  describe the stored landmarks. Mesh surfaces may leave a gap or intersect.
- After replacing either model, run `node tests/avatar_motion.mjs` with
  Node 22.15+ and inspect both signers from the four camera presets in Sign.
