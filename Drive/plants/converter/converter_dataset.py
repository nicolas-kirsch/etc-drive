import torch
import numpy as np
import random,time
from plants import CostumDataset
import matplotlib.pyplot as plt

class ConverterDataset(CostumDataset):
    def __init__(self, random_seed, horizon, h, n_phases_lost=2,
                 fault_t0=300, fault_length=1810,
                 fault_start_angle=None, random_start_angle=False,
                 fault_end_angle=None, random_end_angle=False, lost_phase='c'):
        """
        Fault timing (steps of h; one 50 Hz period = 80 steps; angle 0 deg = peak of v_a):
            fault_t0:           earliest fault start step (fault is active for t_start <= t < t_end).
            fault_length:       nominal fault length in steps.
            fault_start_angle:  None -> start exactly at fault_t0 (default: 300 -> 270 deg).
                                float deg -> first step >= fault_t0 at that grid angle.
            random_start_angle: True -> per-sample start uniformly over one period after fault_t0
                                (overrides fault_start_angle).
            fault_end_angle:    None -> end at t_start + fault_length.
                                float deg -> first step >= t_start + fault_length at that angle.
            random_end_angle:   True -> per-sample extra length uniform in [0, 80) steps
                                (overrides fault_end_angle).
            lost_phase:         phase lost when n_phases_lost == 1: 'a', 'b', 'c' (default, as before)
                                or 'random' (per sample, uniform over a/b/c).
        Defaults reproduce the previous dataset (start 300, end 2110, phase c).
        """
        # experiment and file names
        exp_name = 'Converter'
        file_name = 'data_T'+str(horizon)+'_RS'+str(random_seed)+'.pkl'
        self.h = h
        self.n_phases_lost = n_phases_lost
        self.fault_t0 = fault_t0
        self.fault_length = fault_length
        self.fault_start_angle = fault_start_angle
        self.random_start_angle = random_start_angle
        self.fault_end_angle = fault_end_angle
        self.random_end_angle = random_end_angle
        assert lost_phase in ('a', 'b', 'c', 'random'), lost_phase
        self.lost_phase = lost_phase
        super().__init__(random_seed=random_seed, horizon=horizon, exp_name=exp_name, file_name=file_name)

    @staticmethod
    def angle_to_step(angle_deg, t_min, period=80):
        """First step >= t_min whose grid angle (0 deg = peak of v_a) is angle_deg."""
        k = int(round((angle_deg % 360) / 360 * period)) % period
        return t_min + (k - t_min) % period

    @staticmethod
    def step_to_angle(t, period=80):
        return (t % period) / period * 360

    def fault_times(self, n):
        """Per-sample fault start/end steps (fault active for start <= t < end)."""
        period = int(round(1 / (50 * self.h)))   # 80 steps

        if self.random_start_angle:
            starts = self.fault_t0 + torch.randint(0, period, (n,))
        elif self.fault_start_angle is not None:
            starts = torch.full((n,), self.angle_to_step(self.fault_start_angle, self.fault_t0, period))
        else:
            starts = torch.full((n,), self.fault_t0)

        nominal_ends = starts + self.fault_length
        if self.random_end_angle:
            ends = nominal_ends + torch.randint(0, period, (n,))
        elif self.fault_end_angle is not None:
            ends = torch.tensor([self.angle_to_step(self.fault_end_angle, int(e), period) for e in nominal_ends])
        else:
            ends = nominal_ends
        return starts, ends

    def _generate_data(self, num_samples):
        # generate data
        n_data_total = num_samples
        n_states = 4
        n_w = n_states

        #Double state dim: First for l2 dist (init) then for const dist like vg and tau_l
        d = torch.zeros(n_data_total,self.horizon,n_w*2) 
        e = torch.zeros(n_data_total,self.horizon,2)
        d_norm = torch.zeros(n_data_total,self.horizon,1)

        h = self.h
        V_base = 5000
        P_base = 8e+6
        w_base = 125.66
        Tmax = 46691
        I_base = P_base/V_base

        tau_base = P_base/w_base

        """data_x0 = torch.tensor([1.0000e+0,1.0000e+00,0,  0])

        d[:, 0, :n_w] = data_x0
        d[:,1:,n_w] = 1e+4/tau_base

        ###Add the vg data###
        vg = 2900/V_base  # vg in pu
        w = 2*np.pi*50
        
        d[:,1:,n_w + 2] = vg

        print(int(np.floor(num_samples/2)))
        for t in range(1,d.shape[1]):
    
            d[:,t,2] = vg*(np.cos(w*t*h))
            d[:,t,3] = vg*(np.sin(w*t*h))
        """

        data_x0 = torch.tensor([1.0000e+0*w_base,1.0000e+00*V_base,0,  0])
        #data_x0 = torch.tensor([0,0,0,  0])
        d[:, 0, :n_w] = data_x0
        d[:,:,n_w] = -0.95*Tmax   # load torque from t=0 (the first plant step uses d[:,0])

        ###Add the vg data###
        vg = 3150  # vg in pu
        w = 2*np.pi*50
        

        print(int(np.floor(num_samples/2)))
        offset = torch.rand(d.shape[0])
        offset[:] = 0
        # Shuffle the offset tensor
        offset = offset[torch.randperm(offset.size(0))]

        data_third = int(np.floor(d.shape[0]/3))
        tri_offset = torch.ones((d.shape[0],3))

        if self.n_phases_lost == 1:
            if self.lost_phase == 'random':
                cols = torch.randint(0, 3, (d.shape[0],))
            else:
                cols = torch.full((d.shape[0],), 'abc'.index(self.lost_phase))
            self.lost_phases = cols                    # per-sample lost phase (0=a, 1=b, 2=c)
            tri_offset[torch.arange(d.shape[0]), cols] = offset
        elif self.n_phases_lost == 2:
            print("Quaqua")
            tri_offset[:,2] = offset
            tri_offset[:,1] = offset
        elif self.n_phases_lost == 3:
            tri_offset[:,2] = offset
            tri_offset[:,1] = offset
            tri_offset[:,0] = offset
        else: 
            print("Here here ")
            tri_offset[:data_third,2] = offset[:data_third]
            tri_offset[:data_third,1] = offset[:data_third]
            tri_offset[:data_third,0] = offset[:data_third]

            tri_offset[data_third:data_third*2,1] = offset[data_third:data_third*2]
            tri_offset[data_third:data_third*2,0] = offset[data_third:data_third*2]

            tri_offset[data_third*2:,0] = offset[data_third*2:]




        # shuffle columns independently per row
        """for i in range(d.shape[0]):
            tri_offset[i,:] = tri_offset[i, torch.randperm(3)]"""
        va_full = torch.zeros((d.shape[0],d.shape[1],1))
        vb_full = torch.zeros((d.shape[0],d.shape[1],1))
        vc_full = torch.zeros((d.shape[0],d.shape[1],1))

        fault_starts, fault_ends = self.fault_times(d.shape[0])
        self.fault_starts, self.fault_ends = fault_starts, fault_ends
        
        for t in range(d.shape[1]):
            theta = w * t * h
            
            # base cosines (batch-independent)
            cos_a = np.cos(theta)
            cos_b = np.cos(theta - 2*np.pi/3)
            cos_c = np.cos(theta + 2*np.pi/3)

            # expand to batch
            cos_a = torch.full((d.shape[0],), cos_a)
            cos_b = torch.full((d.shape[0],), cos_b)
            cos_c = torch.full((d.shape[0],), cos_c)

            """# random offset per batch
            if 300 < t < 800:

                #offset[0:10] = 0
                #offset[-1] = 0.5
                va = tri_offset[:,0] * vg * cos_a
                vb = tri_offset[:,1] * vg * cos_b
                vc = tri_offset[:,2] * vg * cos_c
            else:
                va = vg * cos_a
                vb = vg * cos_b
                vc = vg * cos_c"""


            # Determine which samples are currently in fault
            in_fault = (t >= fault_starts) & (t < fault_ends)

            # Compute va, vb, vc with or without fault
            va = torch.where(in_fault, tri_offset[:,0] * vg * cos_a, vg * cos_a)
            vb = torch.where(in_fault, tri_offset[:,1] * vg * cos_b, vg * cos_b)
            vc = torch.where(in_fault, tri_offset[:,2] * vg * cos_c, vg * cos_c)


            # Clarke transform (batch-wise)
            v_alpha = (2/3) * (va - 0.5*vb - 0.5*vc)
            v_beta  = (2/3) * ((np.sqrt(3)/2)*vb - (np.sqrt(3)/2)*vc)

            va_full[:,t,0] = va
            vb_full[:,t,0] = vb
            vc_full[:,t,0] = vc

            d[:, t, n_w+2] = v_alpha
            d[:, t, n_w+3] = v_beta

        # Choose a few random samples to visualize
        
        """plt.figure(figsize=(12, 8))
        plt.plot(d[0,2240:2320,n_w+2], label='v_alpha')
        plt.plot(d[0,2240:2320,n_w+3], label='v_beta')
        plt.title(f"Sample 0 — First 80 timesteps of Clarke Transform Voltages")
        plt.ylabel("Voltage [V]")
        plt.legend()
        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.show()
        """

        """n_plot = 5
        sample_ids = torch.randint(0, d.shape[0], (n_plot,))

        t = torch.arange(d.shape[1]) * h

        plt.figure(figsize=(12, 8))

        for i, idx in enumerate(sample_ids):
            plt.subplot(n_plot, 1, i+1)
            plt.plot(range(200,400), va_full[idx,200:400,0], label='va')
            plt.plot(range(200,400), vb_full[idx,200:400,0], label='vb')
            plt.plot(range(200,400), vc_full[idx,200:400,0], label='vc')
            plt.title(f"Sample {idx.item()} — Randomized Fault Start")
            plt.ylabel("Voltage [V]")
            if i == 0:
                plt.legend()
            if i < n_plot - 1:
                plt.xticks([])

        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.show()"""
        # Create a figure with a 2x2 grid of subplots
        

        plt.show()
        #d = d[torch.randperm(d.size(0))]

        return d

