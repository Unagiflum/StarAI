"""Process-local PPO precision variants. The application never imports these."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from .gpu_variants import precision


MODES = ("control", "direct", "autocast", "backward", "critic", "split")


def gradient_linear(torch, split):
    """Keep F.linear, activations, bias gradients and Adam in float32."""

    def pieces(x):
        high = x.bfloat16()
        low = (x - high.float()).bfloat16() if split else None
        return high, low

    def product(a, b, transpose=False):
        def mm(x, y):
            # CUDA accumulates into a float32 result. CPU only emulates
            # rounded operands for small algebra and integration tests.
            if transpose:
                x = x.t()
            if x.is_cuda:
                return torch.mm(x, y, out_dtype=torch.float32)
            return torch.mm(x.float(), y.float())

        result = mm(a[0], b[0])
        if split:
            result.add_(mm(a[0], b[1])).add_(mm(a[1], b[0]))
        return result

    class Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias):
            if x.ndim != 2 or x.dtype != torch.float32 or bias is None:
                raise ValueError("Expected a float32 PPO hidden layer")
            ctx.save_for_backward(x, weight)
            return torch.nn.functional.linear(x, weight, bias)

        @staticmethod
        def backward(ctx, grad):
            x, weight = ctx.saved_tensors
            incoming = pieces(grad)
            dx = product(incoming, pieces(weight)) if ctx.needs_input_grad[0] else None
            dw = product(incoming, pieces(x), transpose=True)
            return dx, dw, grad.sum(0)

    return Linear.apply


@contextmanager
def mode(model, name):
    """Patch just these networks for one learner update."""
    if name not in MODES:
        raise ValueError(name)
    torch = model.torch
    with ExitStack() as stack:
        if name == "direct":
            # A mock records the entire CUDA input tensor in its call history
            # until garbage collection, skewing later peak memory readings.
            stack.enter_context(patch.object(model, "_can_cache_teacher", lambda inputs: False))
        elif name == "autocast":
            stack.enter_context(precision(torch, "bf16"))
        elif name in ("backward", "critic", "split"):
            linear = gradient_linear(torch, name == "split")
            if next(model.critic.parameters()).is_cuda:
                settings = torch.backends.cuda.matmul
                key = "allow_bf16_reduced_precision_reduction"
                stack.callback(setattr, settings, key, getattr(settings, key))
                setattr(settings, key, False)

            def wrap(layer):
                original = layer.forward

                def forward(x):
                    if not torch.is_grad_enabled():
                        return original(x)
                    return linear(x, layer.weight, layer.bias)
                return forward

            networks = [model.critic]
            if name != "critic":
                networks.append(model.policy.layers)
            for network in networks:
                # Keep both output heads on the standard autograd path.
                for layer in list(network.children())[:-1]:
                    if isinstance(layer, torch.nn.Linear):
                        stack.enter_context(patch.object(layer, "forward", wrap(layer)))
        yield
