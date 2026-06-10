#!/usr/bin/env python3
"""
Visualization script for Milestone 02: Streaming Operator
Reads output from milestone02_output.txt and creates a quiver plot.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys

def read_data(filename):
    """Read simulation output file."""
    x = []
    y = []
    density = []
    vx = []
    vy = []
    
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
    
    # Reshape to 2D grid
    # Find unique x and y values
    unique_x = np.unique(x)
    unique_y = np.unique(y)
    
    nx = len(unique_x)
    ny = len(unique_y)
    
    # Create 2D arrays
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

def plot_velocity_field(x, y, density, vx, vy, filename="milestone02_plot.png"):
    """Create a quiver plot of the velocity field."""
    plt.figure(figsize=(12, 8))
    
    # Create grid for quiver
    X, Y = np.meshgrid(x, y)
    
    # Plot density as background
    plt.subplot(1, 2, 1)
    im = plt.pcolormesh(X, Y, density.T, shading='auto', cmap='viridis')
    plt.colorbar(im, label='Density')
    plt.quiver(X, Y, vx.T, vy.T, color='red', scale=20)
    plt.title('Density with Velocity Vectors')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    
    # Plot velocity field with streamlines
    plt.subplot(1, 2, 2)
    plt.streamplot(X, Y, vx.T, vy.T, density=1.5, color='blue', linewidth=1)
    plt.quiver(X, Y, vx.T, vy.T, color='red', scale=20)
    plt.title('Velocity Field (Streamlines)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Plot saved to {filename}")
    plt.show()

def plot_density_animation(x, y, base_filename="milestone02_step", num_frames=10):
    """Create an animation from multiple output files."""
    import glob
    import os
    
    files = sorted(glob.glob(f"{base_filename}_*.txt"))
    if not files:
        print("No output files found for animation.")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    X, Y = np.meshgrid(x, y)
    
    def update(frame):
        ax.clear()
        filename = files[frame]
        _, _, density, vx, vy = read_data(filename)
        
        im = ax.pcolormesh(X, Y, density.T, shading='auto', cmap='viridis')
        ax.quiver(X, Y, vx.T, vy.T, color='red', scale=20)
        # Extract step number from filename for title
        step_num = filename.split('_')[-1].split('.')[0]
        ax.set_title(f'Streaming Operator - Step {step_num}')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.axis('equal')
        
        return im,
    
    ani = animation.FuncAnimation(fig, update, frames=len(files), interval=200)
    ani.save(f'{base_filename}_animation.mp4', writer='ffmpeg', fps=5)
    print(f"Animation saved to {base_filename}_animation.mp4")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        filename = sys.argv[1]
    else:
        # Check if frame files exist
        import glob
        frame_files = glob.glob("milestone02_step_*.txt")
        if frame_files:
            # If frame files exist, use the first one and make animation
            filename = frame_files[0]
        else:
            filename = "milestone02_output.txt"
    
    try:
        import matplotlib.animation as animation
        has_animation = True
    except ImportError:
        has_animation = False
        print("Warning: matplotlib.animation not available, skipping animation")
    
    # Read data
    x, y, density, vx, vy = read_data(filename)
    
    # Plot single frame
    plot_velocity_field(x, y, density, vx, vy)
    
    # Create animation if frame files exist
    if has_animation:
        import glob
        frame_files = sorted(glob.glob("milestone02_step_*.txt"))
        if len(frame_files) >= 2:
            print(f"Found {len(frame_files)} frame files, creating animation...")
            plot_density_animation(x, y)
        else:
            print("Single frame only. To create animation, run simulation with save_interval > 0")
