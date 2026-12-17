# Vision-Language-Action

Vision-language-action models use model-specific action contracts rather than
the standard text-generation output. Choose the guide for the checkpoint and
runtime:

| Model | Input | Output | Executable |
|---|---|---|---|
| [Alpamayo-R1](alpamayo.md) | camera frames, instruction, past trajectory | future acceleration/curvature trajectory | `action_inference` |
| [pi0.5](pi05.md) | camera views, instruction | robot action chunk | `pi05_policy_inference` |
| [GR00T N1.7](gr00t_n1d7.md) | camera views, instruction, robot state | robot action chunk | `gr00t_policy_inference` |

Each workflow exports on CPU, builds all required TensorRT engines on the target, and invokes one
end-to-end runtime executable. For Cosmos3-Edge policy, see [World-Action Models](../wam/index.md).

```{toctree}
:maxdepth: 1
:hidden:

alpamayo.md
pi05.md
gr00t_n1d7.md
```
