"""Drive one FD objective and one student update without a policy batch."""


class FDSteps:
    """The FD engine owns the real data; this iterator only drives trainer ticks."""

    def __init__(self, steps):
        self.steps = steps

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            yield dict(mode=['forward_dynamics'], video=[], fd_only=True)


def update_student(trainer, engine, model, optimizer, scheduler, grad_scaler, iteration):
    # Engine.update averages the complete local FD block budget and backpropagates
    # once per block. It must not be divided by the old policy accumulation count.
    loss = engine.update(iteration)
    model.on_after_backward()
    trainer.callbacks.on_after_backward(model, iteration=iteration)
    with engine.timed('student_optimizer'):
        trainer.callbacks.on_before_optimizer_step(model, optimizer, scheduler, grad_scaler, iteration=iteration)
        model.on_before_optimizer_step(optimizer, scheduler, iteration=iteration)
        trainer._optimizer_step(model, optimizer, scheduler, grad_scaler, iteration=iteration)
        trainer.callbacks.on_before_zero_grad(model, optimizer, scheduler, iteration=iteration)
        model.on_before_zero_grad(optimizer, scheduler, iteration=iteration)
        trainer._zero_grad(model, optimizer, iteration)
    return dict(fd_loss=loss.detach()), loss.detach(), 0
