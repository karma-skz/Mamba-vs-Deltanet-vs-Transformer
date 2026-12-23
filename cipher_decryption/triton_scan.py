import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


LANES_PER_PROGRAM = 256
WARPS_PER_PROGRAM = 2


def triton_scan_available():
    return triton is not None and torch.cuda.is_available()


if triton is not None:

    # each program walks a block of independent recurrences through time,
    # keeping the running state in registers
    @triton.jit
    def forward_recurrence_kernel(
        decay_pointer,
        input_pointer,
        state_pointer,
        sequence_length,
        lane_count,
        LANES: tl.constexpr,
    ):
        batch_index = tl.program_id(0).to(tl.int64)
        lane_index = tl.program_id(1) * LANES + tl.arange(0, LANES)
        lane_is_valid = lane_index < lane_count
        batch_offset = batch_index * sequence_length * lane_count
        state = tl.zeros([LANES], dtype=tl.float32)
        for time_step in range(sequence_length):
            element_index = batch_offset + time_step * lane_count + lane_index
            decay = tl.load(
                decay_pointer + element_index, mask=lane_is_valid, other=0.0
            )
            new_input = tl.load(
                input_pointer + element_index, mask=lane_is_valid, other=0.0
            )
            state = decay * state + new_input
            tl.store(state_pointer + element_index, state, mask=lane_is_valid)

    @triton.jit
    def backward_recurrence_kernel(
        decay_pointer,
        state_pointer,
        state_gradient_pointer,
        decay_gradient_pointer,
        input_gradient_pointer,
        sequence_length,
        lane_count,
        LANES: tl.constexpr,
    ):
        batch_index = tl.program_id(0).to(tl.int64)
        lane_index = tl.program_id(1) * LANES + tl.arange(0, LANES)
        lane_is_valid = lane_index < lane_count
        batch_offset = batch_index * sequence_length * lane_count
        input_gradient = tl.zeros([LANES], dtype=tl.float32)
        for steps_from_end in range(sequence_length):
            time_step = sequence_length - 1 - steps_from_end
            element_index = batch_offset + time_step * lane_count + lane_index
            state_gradient = tl.load(
                state_gradient_pointer + element_index, mask=lane_is_valid, other=0.0
            )
            has_next_step = time_step + 1 < sequence_length
            next_decay = tl.load(
                decay_pointer + element_index + lane_count,
                mask=lane_is_valid & has_next_step,
                other=0.0,
            )
            # the adjoint is the same recurrence run backwards
            input_gradient = state_gradient + next_decay * input_gradient
            has_previous_step = time_step > 0
            previous_state = tl.load(
                state_pointer + element_index - lane_count,
                mask=lane_is_valid & has_previous_step,
                other=0.0,
            )
            tl.store(
                input_gradient_pointer + element_index,
                input_gradient,
                mask=lane_is_valid,
            )
            tl.store(
                decay_gradient_pointer + element_index,
                previous_state * input_gradient,
                mask=lane_is_valid,
            )


def launch_grid(batch_size, lane_count):
    return (batch_size, triton.cdiv(lane_count, LANES_PER_PROGRAM))


class LinearRecurrenceScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decay, new_input):
        if decay.shape != new_input.shape or decay.ndim < 3:
            raise ValueError(
                "Expected matching [batch, time, ...] decay and input tensors"
            )
        if decay.dtype != torch.float32 or new_input.dtype != torch.float32:
            raise ValueError("The Triton recurrence scan computes in float32")
        decay = decay.contiguous()
        new_input = new_input.contiguous()
        batch_size, sequence_length = decay.shape[:2]
        lane_count = math.prod(decay.shape[2:])
        states = torch.empty_like(new_input)
        if states.numel():
            forward_recurrence_kernel[launch_grid(batch_size, lane_count)](
                decay,
                new_input,
                states,
                sequence_length,
                lane_count,
                LANES=LANES_PER_PROGRAM,
                num_warps=WARPS_PER_PROGRAM,
            )
        ctx.save_for_backward(decay, states)
        return states

    @staticmethod
    def backward(ctx, state_gradient):
        decay, states = ctx.saved_tensors
        state_gradient = state_gradient.contiguous()
        batch_size, sequence_length = decay.shape[:2]
        lane_count = math.prod(decay.shape[2:])
        decay_gradient = torch.empty_like(decay)
        input_gradient = torch.empty_like(decay)
        if decay.numel():
            backward_recurrence_kernel[launch_grid(batch_size, lane_count)](
                decay,
                states,
                state_gradient,
                decay_gradient,
                input_gradient,
                sequence_length,
                lane_count,
                LANES=LANES_PER_PROGRAM,
                num_warps=WARPS_PER_PROGRAM,
            )
        return decay_gradient, input_gradient


def linear_recurrence_scan(decay, new_input):
    return LinearRecurrenceScan.apply(decay, new_input)
