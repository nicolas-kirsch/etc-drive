import argparse, math


# argument parser
def argument_parser():
    parser = argparse.ArgumentParser(description="Mechanical experiment.")

    # experiment
    parser.add_argument('--random-seed', type=int, default=1, help='Random seed. Default is 5.')

    # stiffness
    parser.add_argument('--lower-stiff', type=bool, default=False, help='Make the system less stiff to speed computation')

    # dataset
    parser.add_argument('--horizon', type=int, default=int(1e+4), help='Time horizon for the computation. Default is 24.')
    parser.add_argument('--train-horizon', type=int, default=int(1e+4), help='Time horizon for the computation. Default is 24.')

    parser.add_argument('--state-dim', type=int, default=1, help='Number of states of the LTI Plant. Default is 1.')
    parser.add_argument('--num-rollouts', type=int, default=10, help='Number of rollouts in the training data. Default is 30.')
    parser.add_argument('--phase-loss', type=int, default=2, help='How many phases are lost in the fault. Default is 2.')

    # fault timing (1 grid period = 80 steps; 0 deg = peak of v_a)
    parser.add_argument('--fault-t0', type=int, default=300, help='Earliest fault start step. Default 300 (= 270 deg).')
    parser.add_argument('--fault-length', type=int, default=1810, help='Nominal fault length in steps. Default 1810 (end at 2110 = 135 deg).')
    parser.add_argument('--fault-start-angle', type=float, default=None, help='Fault start grid angle [deg]: start at the first step >= fault-t0 with this angle. Default: start exactly at fault-t0.')
    parser.add_argument('--random-start-angle', action='store_true', help='Per-rollout random start angle (uniform over one period after fault-t0).')
    parser.add_argument('--fault-end-angle', type=float, default=None, help='Fault end grid angle [deg]: end at the first step >= start + fault-length with this angle.')
    parser.add_argument('--random-end-angle', action='store_true', help='Per-rollout random end angle (adds 0..79 steps to the fault length).')

    # optimizer
    parser.add_argument('--batch-size', type=int, default=3, help='Number of forward trajectories of the closed-loop system at each step. Default is 5.')
    parser.add_argument('--epochs', type=int, default=10, help='Total number of epochs for training. Default is 5000 if collision avoidance, else 100.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate. Default is 2e-3 if collision avoidance, else 5e-3.')
    parser.add_argument('--log-epoch', type=int, default=-1, help='Frequency of logging in epochs. Default is 0.1 * epochs.')
    parser.add_argument('--grad-clip', type=float, default=0, help='Max total grad norm (torch clip_grad_norm_). 0 = no clipping (norm is still logged). Default 0.')
    parser.add_argument('--normalize-loss', action='store_true', help='Divide the loss by the base controller loss on the training data (1.0 = base controller). Gradients and --grad-clip scale accordingly.')
    parser.add_argument('--grad-start', type=int, default=0, help='Simulate steps t < grad-start without autograd (no gradient, no graph memory). Default 0 = full BPTT.')
    parser.add_argument('--return-best', type=bool, default=True, help='Return the best model on the validation data among all logged iterations. The train data can be used instead of validation data. The Default is True.')


    # controller
    parser.add_argument('--cont-init-std', type=float, default=0.1, help='Initialization std for controller params. Default is 0.1.')
    parser.add_argument('--dim-internal', type=int, default=10, help='Dimension of the internal state of the controller. Adjusts the size of the linear part of REN. Default is 10.')
    parser.add_argument('--l', type=int, default=10, help='size of the non-linear part of REN. Default is 8.')   # default was 4

    # initial condition
    parser.add_argument('--ss-init', type=str, default='steady_state_init.pt', help='Steady-state snapshot (from compute_steady_state.py, relative to experiments/Converter) to start every rollout from. "none" = original hard-coded start. Default steady_state_init.pt.')

    # rPB inputs
    parser.add_argument('--ren-input', type=str, default='delta', choices=['gated', 'delta'], help='REN input: "delta" = grid-voltage deviations (ungated) + windowed state context; "gated" = original gated signals. Default delta.')
    parser.add_argument('--hold-steps', type=int, default=-1, help='Keep the fault window open this many steps after the fault clears (e.g. 400 = 100 ms). -1 = close at the next v_beta zero crossing (original). Default -1.')

    # loss
    parser.add_argument('--alpha-v-max', type=float, default=0, help='Weight of the loss due to control input "u". Default is 0.1/400.')  #TODO: 400 is output_amplification^2
    parser.add_argument('--alpha-i-max', type=float, default=0, help='Weight of the loss due to control input "u". Default is 0.1/400.')  #TODO: 400 is output_amplification^2
    parser.add_argument('--Q', type=float, default=1, help='Weight of the loss due to control input "u". Default is 0.1/400.')  #TODO: 400 is output_amplification^2
    parser.add_argument('--alpha-col', type=float, default=100, help='Weight of the collision avoidance loss. Default is 100 if "col-av" is True, else None.')
    parser.add_argument('--alpha-obst', type=float, default=5e3, help='Weight of the obstacle avoidance loss. Default is 5e3 if "obst-av" is True, else None.')
    parser.add_argument('--min-dist', type=float, default=1.0, help='TODO. Default is 1.0 if "col-av" is True, else None.')  #TODO: add help


    

    args = parser.parse_args()


    if args.log_epoch == -1 or args.log_epoch is None:
        args.log_epoch = math.ceil(float(args.epochs)/10)


    return args


def print_args(args):
    msg = '\n[INFO] Dataset:  -- num_rollouts: %i' % args.num_rollouts
    msg += ' -- test horizon: %i' % args.horizon + ' -- train horizon: %i' % args.train_horizon

    msg += '\n[INFO] FAULT TYPE: phase lost: %i' % args.phase_loss 
    msg += ' -- t0: %i -- length: %i -- start angle: %s -- end angle: %s' % (
        args.fault_t0, args.fault_length,
        'random' if args.random_start_angle else (args.fault_start_angle if args.fault_start_angle is not None else 'at t0'),
        'random' if args.random_end_angle else (args.fault_end_angle if args.fault_end_angle is not None else 'at t0+length'))

    msg += '\n[INFO] Controller: dimension of the internal state: %i' % args.dim_internal
    msg += ' -- dim_nl: %i' % args.l + ' -- cont_init_std: %.2f'% args.cont_init_std


    msg += '\n[INFO] Optimizer: lr: %.2e' % args.lr
    msg += ' -- batch_size: %i' % args.batch_size + ', -- return best model for validation data among logged epochs:' + str(args.return_best)
    msg += ' -- REN input: %s -- hold steps: %s' % (args.ren_input, args.hold_steps if args.hold_steps >= 0 else 'zero-crossing')
    msg += '\n[INFO] Initial state: %s' % args.ss_init
    msg += '\n[INFO] Gradients: clip norm: %s -- grad start step: %i -- normalized loss: %s' % (
        args.grad_clip if args.grad_clip > 0 else 'off', args.grad_start, args.normalize_loss)

    return msg

