#!/usr/bin/env python3
"""
Video generation script for Lattice Boltzmann milestones.
Looks in milestone subdirectories (02, 03, etc.) for frame files.
"""

import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import sys


def read_data(filename):
    """Read simulation output file."""
    x, y, density, vx, vy = [], [], [], [], []
    
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 5:
                x.append(int(parts[0]))
                y.append(int(parts[1]))
                density.append(float(parts[2]))
                vx.append(float(parts[3]))
                vy.append(float(parts[4]))
    
    x = np.array(x)
    y = np.array(y)
    density = np.array(density)
    vx = np.array(vx)
    vy = np.array(vy)
    
    unique_x = np.unique(x)
    unique_y = np.unique(y)
    nx = len(unique_x)
    ny = len(unique_y)
    
    density_2d = np.zeros((nx, ny))
    vx_2d = np.zeros((nx, ny))
    vy_2d = np.zeros((nx, ny))
    
    for i, xi in enumerate(unique_x):
        for j, yj in enumerate(unique_y):
            idx = np.where((x == xi) & (y == yj))[0][0]
            density_2d[i, j] = density[idx]
            vx_2d[i, j] = vx[idx]
            vy_2d[i, j] = vy[idx]
    
    return unique_x, unique_y, density_2d, vx_2d, vy_2d


def create_video(ms_dir, output_file):
    """Create MP4 video from frame files in ms_dir."""
    import matplotlib.animation as animation
    
    frame_files = sorted(glob.glob(os.path.join(ms_dir, "milestone*_step_*.txt")))
    if not frame_files:
        print(f"Error: No milestone*_step_*.txt files found in {ms_dir}/")
        return
    
    base_pattern = os.path.basename(frame_files[0]).rsplit('_', 1)[0]
    print(f"Found {len(frame_files)} frames for {base_pattern} in {ms_dir}.")
    print(f"Creating video: {output_file}")
    
    x, y, _, _, _ = read_data(frame_files[0])
    X, Y = np.meshgrid(x, y)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    def update(frame):
        ax.clear()
        _, _, density, vx, vy = read_data(frame_files[frame])
        
        im = ax.pcolormesh(X, Y, density.T, shading='auto', cmap='viridis')
        quiv = ax.quiver(X, Y, vx.T, vy.T, color='red', scale=20)
        step_num = os.path.basename(frame_files[frame]).split('_')[-1].split('.')[0]
        ax.set_title(f'Step {step_num}')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.axis('equal')
        
        return im, quiv
    
    ani = animation.FuncAnimation(fig, update, frames=len(frame_files), interval=200)
    ani.save(output_file, writer='ffmpeg', fps=10, dpi=150)
    plt.close()
    print(f"Video saved to {output_file}")


if __name__ == "__main__":
    print("Lattice Boltzmann Video Generator")
    print("=" * 40)
    
    # Find milestone subdirectories (02, 03, milestone02, milestone03, etc.)
    all_dirs = [d for d in os.listdir('.') if os.path.isdir(d)]
    ms_dirs = [d for d in all_dirs if d.isdigit() or d.startswith('milestone')]
    
    if not ms_dirs:
        print("Error: No milestone subdirectories (02, 03, milestone02, etc.) found.")
        sys.exit(1)
    
    print("Available milestones:", ', '.join(ms_dirs))
    ms = input("Select milestone: ").strip()
    
    if ms not in ms_dirs:
        print(f"Error: '{ms}' not found. Available: {', '.join(ms_dirs)}")
        sys.exit(1)
    
    output_file = f"{ms}_animation.mp4"
    
    try:
        create_video(ms, output_file)
    except ImportError:
        print("Error: matplotlib.animation or ffmpeg not available.")
        print("Install with: pip install matplotlib ffmpeg-python")
