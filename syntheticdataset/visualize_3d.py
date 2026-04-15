"""
3D Visualization của Synthetic Dataset Trajectories
Hỗ trợ:
- Hiển thị quỹ đạo bóng trong 3D
- Hiển thị lạc bàn TT
- Hiển thị các điểm bounce
- Hiển thị vận tốc vector
- Animation quỹ đạo
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
import sys
from pathlib import Path

# Fix import path
if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from paths import data_path
    from syntheticdataset.helper import (
        table_connections, table_points, 
        TABLE_HEIGHT, TABLE_WIDTH, TABLE_LENGTH, NET_TOTAL_HEIGHT
    )
except ImportError:
    # Fallback for direct script execution
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from paths import data_path
    from syntheticdataset.helper import (
        table_connections, table_points, 
        TABLE_HEIGHT, TABLE_WIDTH, TABLE_LENGTH, NET_TOTAL_HEIGHT
    )


class TrajectoryVisualizer:
    """Visualize synthetic ball trajectories in 3D"""
    
    def __init__(self, folder='syntheticdata'):
        self.data_path = os.path.join(data_path, folder)
        self.modes = ['final_lose', 'final_win', 'first_good', 'first_short', 'first_long', 'intermediate']
        self.directions = ['left_to_right', 'right_to_left']
    
    def load_trajectory(self, mode, direction, trajectory_id):
        """Load a single trajectory
        
        Args:
            mode: Trajectory type (e.g., 'final_win', 'intermediate')
            direction: Direction (e.g., 'left_to_right', 'right_to_left')
            trajectory_id: Trajectory number (int)
            
        Returns:
            dict: Contains positions, velocities, rotations, times, etc.
        """
        traj_path = os.path.join(
            self.data_path, mode, direction, f'trajectory_{trajectory_id:04d}'
        )
        
        if not os.path.exists(traj_path):
            print(f"❌ Path không tồn tại: {traj_path}")
            return None
        
        data = {}
        try:
            data['positions'] = np.load(os.path.join(traj_path, 'positions.npy'))      # (T, 3)
            data['velocities'] = np.load(os.path.join(traj_path, 'velocities.npy'))    # (T, 3)
            data['rotations'] = np.load(os.path.join(traj_path, 'rotations.npy'))      # (T, 3)
            data['times'] = np.load(os.path.join(traj_path, 'times.npy'))              # (T,)
            data['bounces'] = np.load(os.path.join(traj_path, 'bounces.npy'))          # Bounce times
            data['mode'] = mode
            data['direction'] = direction
            data['id'] = trajectory_id
            
            print(f"✅ Tải thành công: {mode}/{direction}/trajectory_{trajectory_id:04d}")
            print(f"   - Frames: {len(data['positions'])}")
            print(f"   - Duration: {data['times'][-1]:.3f}s")
            print(f"   - Bounces: {len(data['bounces'])}")
            
            return data
        except Exception as e:
            print(f"❌ Lỗi load file: {e}")
            return None
    
    def plot_static(self, trajectory_data, show_velocity=False, show_bounces=True):
        """Vẽ quỹ đạo 3D tĩnh
        
        Args:
            trajectory_data: Dict từ load_trajectory()
            show_velocity: Có hiển thị velocity vector
            show_bounces: Có hiển thị bounce points
        """
        if trajectory_data is None:
            return
        
        pos = trajectory_data['positions']
        vel = trajectory_data['velocities'] if show_velocity else None
        bounces = trajectory_data['bounces'] if show_bounces else []
        
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # Vẽ quỹ đạo
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 'b-', linewidth=2, label='Trajectory')
        
        # Điểm bắt đầu & kết thúc
        ax.scatter(*pos[0], color='green', s=100, marker='o', label='Start', zorder=5)
        ax.scatter(*pos[-1], color='red', s=100, marker='x', label='End', zorder=5)
        
        # Bounce points
        if show_bounces and len(bounces) > 0:
            bounce_indices = [np.argmin(np.abs(trajectory_data['times'] - b)) for b in bounces]
            bounce_positions = pos[bounce_indices]
            ax.scatter(bounce_positions[:, 0], bounce_positions[:, 1], bounce_positions[:, 2],
                      color='orange', s=150, marker='^', label='Bounces', zorder=5)
        
        # Vẽ velocity vectors (mỗi 5 frame)
        if show_velocity and vel is not None:
            step = max(1, len(pos) // 20)  # 20 vectors max
            for i in range(0, len(pos), step):
                scale = 0.5
                ax.quiver(pos[i, 0], pos[i, 1], pos[i, 2],
                         vel[i, 0]*scale, vel[i, 1]*scale, vel[i, 2]*scale,
                         color='cyan', alpha=0.6, length=0.1)
        
        # Vẽ bàn TT
        self._draw_table(ax)
        
        # Cài đặt axes
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Y (m)', fontsize=10)
        ax.set_zlabel('Z (m)', fontsize=10)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-2, 2)
        ax.set_zlim(0, 2)
        
        title = f"Trajectory: {trajectory_data['mode']} ({trajectory_data['direction']})"
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_animated(self, trajectory_data, interval=50, save_path=None):
        """Vẽ quỹ đạo 3D với animation
        
        Args:
            trajectory_data: Dict từ load_trajectory()
            interval: Delay tính bằng ms (mặc định 50ms)
            save_path: Path để save animation (nếu muốn)
        """
        if trajectory_data is None:
            return
        
        pos = trajectory_data['positions']
        
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # Khởi tạo plot objects
        line, = ax.plot([], [], [], 'b-', linewidth=2, label='Trajectory')
        point, = ax.plot([], [], [], 'ro', markersize=8)
        
        # Vẽ bàn TT
        self._draw_table(ax)
        
        # Cài đặt axes
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Y (m)', fontsize=10)
        ax.set_zlabel('Z (m)', fontsize=10)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-2, 2)
        ax.set_zlim(0, 2)
        
        title = f"Trajectory: {trajectory_data['mode']} ({trajectory_data['direction']})"
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # Timeline text
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, 
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        def init():
            line.set_data([], [])
            line.set_3d_properties([])
            point.set_data([], [])
            point.set_3d_properties([])
            time_text.set_text('')
            return line, point, time_text
        
        def animate(frame):
            # Vẽ trajectory từ start đến frame hiện tại
            line.set_data(pos[:frame+1, 0], pos[:frame+1, 1])
            line.set_3d_properties(pos[:frame+1, 2])
            
            # Vẽ điểm hiện tại
            point.set_data([pos[frame, 0]], [pos[frame, 1]])
            point.set_3d_properties([pos[frame, 2]])
            
            # Update time text
            time_text.set_text(f"Frame: {frame+1}/{len(pos)} | Time: {trajectory_data['times'][frame]:.3f}s")
            
            return line, point, time_text
        
        anim = FuncAnimation(fig, animate, init_func=init, frames=len(pos),
                           interval=interval, blit=True, repeat=True)
        
        if save_path:
            print(f"💾 Saving animation to {save_path}...")
            anim.save(save_path, writer='ffmpeg', dpi=100)
            print(f"✅ Animation saved!")
        
        plt.tight_layout()
        plt.show()
    
    def plot_comparison(self, mode, direction, num_trajectories=4):
        """So sánh nhiều quỹ đạo cùng một lúc
        
        Args:
            mode: Trajectory type
            direction: Direction
            num_trajectories: Số quỹ đạo để hiển thị
        """
        fig = plt.figure(figsize=(16, 12))
        
        for idx in range(num_trajectories):
            traj = self.load_trajectory(mode, direction, idx)
            if traj is None:
                continue
            
            ax = fig.add_subplot(2, 2, idx+1, projection='3d')
            
            pos = traj['positions']
            ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 'b-', linewidth=1.5)
            ax.scatter(*pos[0], color='green', s=80, marker='o', label='Start')
            ax.scatter(*pos[-1], color='red', s=80, marker='x', label='End')
            
            self._draw_table_simple(ax)
            
            ax.set_xlabel('X (m)', fontsize=8)
            ax.set_ylabel('Y (m)', fontsize=8)
            ax.set_zlabel('Z (m)', fontsize=8)
            ax.set_xlim(-4, 4)
            ax.set_ylim(-2, 2)
            ax.set_zlim(0, 2)
            ax.set_title(f"Trajectory {idx:04d}", fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        fig.suptitle(f"Comparison: {mode} - {direction}", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def print_trajectory_info(self, trajectory_data):
        """In thông tin chi tiết về quỹ đạo"""
        if trajectory_data is None:
            return
        
        pos = trajectory_data['positions']
        vel = trajectory_data['velocities']
        rot = trajectory_data['rotations']
        times = trajectory_data['times']
        bounces = trajectory_data['bounces']
        
        print(f"\n{'='*60}")
        print(f"📊 TRAJECTORY INFO: {trajectory_data['mode']} - {trajectory_data['direction']}")
        print(f"{'='*60}")
        
        print(f"🎯 Duration: {times[-1]:.3f}s ({len(pos)} frames @ {len(pos)/times[-1]:.1f} fps)")
        print(f"🏓 Bounces: {len(bounces)} timing: {[f'{b:.3f}s' for b in bounces]}")
        
        print(f"\n📍 Position Stats:")
        print(f"   Start: ({pos[0,0]:.3f}, {pos[0,1]:.3f}, {pos[0,2]:.3f})")
        print(f"   End:   ({pos[-1,0]:.3f}, {pos[-1,1]:.3f}, {pos[-1,2]:.3f})")
        print(f"   Max Z: {np.max(pos[:,2]):.3f}m")
        print(f"   Bounds X: [{np.min(pos[:,0]):.3f}, {np.max(pos[:,0]):.3f}]")
        print(f"   Bounds Y: [{np.min(pos[:,1]):.3f}, {np.max(pos[:,1]):.3f}]")
        
        print(f"\n⚡ Velocity Stats:")
        speeds = np.linalg.norm(vel, axis=1)
        print(f"   Max speed: {np.max(speeds):.3f} m/s")
        print(f"   Avg speed: {np.mean(speeds):.3f} m/s")
        print(f"   Init speed: {speeds[0]:.3f} m/s")
        
        print(f"\n🌀 Spin (Angular Velocity) Stats:")
        spin_magnitudes = np.linalg.norm(rot, axis=1)  # |ω| in rad/s
        print(f"   Max spin magnitude: {np.max(spin_magnitudes):.3f} rad/s ({np.max(spin_magnitudes)*30:.1f} RPM)")
        print(f"   Avg spin magnitude: {np.mean(spin_magnitudes):.3f} rad/s ({np.mean(spin_magnitudes)*30:.1f} RPM)")
        print(f"   Init spin magnitude: {spin_magnitudes[0]:.3f} rad/s ({spin_magnitudes[0]*30:.1f} RPM)")
        
        # Spin components
        print(f"\n   Spin Components (ωx, ωy, ωz):")
        print(f"   Start: ({rot[0,0]:.3f}, {rot[0,1]:.3f}, {rot[0,2]:.3f}) rad/s")
        print(f"   End:   ({rot[-1,0]:.3f}, {rot[-1,1]:.3f}, {rot[-1,2]:.3f}) rad/s")
        
        # Spin axis (dominant rotation)
        idx_max_spin = np.argmax(spin_magnitudes)
        dominant_axis = rot[idx_max_spin] / spin_magnitudes[idx_max_spin]
        print(f"   At max spin: axis = ({dominant_axis[0]:.3f}, {dominant_axis[1]:.3f}, {dominant_axis[2]:.3f}) rad/s")
        print(f"               magnitude = {spin_magnitudes[idx_max_spin]:.3f} rad/s")
        
        print(f"{'='*60}\n")
    
    def _draw_table(self, ax):
        """Vẽ bàn TT chi tiết"""
        # Vẽ các cạnh bàn
        for i, j in table_connections:
            pts = table_points[[i, j]]
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], 'k-', linewidth=2)
        
        # Vẽ net
        net_x = [0, 0]
        net_y = [-TABLE_WIDTH/2, TABLE_WIDTH/2]
        net_z_low = [TABLE_HEIGHT, TABLE_HEIGHT]
        net_z_high = [NET_TOTAL_HEIGHT, NET_TOTAL_HEIGHT]
        
        ax.plot(net_x, net_y, net_z_low, 'r--', linewidth=1, alpha=0.5)
        ax.plot(net_x, net_y, net_z_high, 'r--', linewidth=1, alpha=0.5)
        for y in net_y:
            ax.plot([0, 0], [y, y], net_z_low, 'r--', linewidth=1, alpha=0.5)
    
    def _draw_table_simple(self, ax):
        """Vẽ bàn TT đơn giản"""
        for i, j in table_connections:
            pts = table_points[[i, j]]
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], 'k-', linewidth=1, alpha=0.7)


if __name__ == "__main__":
    # Ví dụ sử dụng
    visualizer = TrajectoryVisualizer(folder='syntheticdata')
    
    # Load một quỹ đạo
    traj = visualizer.load_trajectory(
        mode='final_lose',
        direction='right_to_left',
        trajectory_id=50
    )
    
    if traj:
        # In thông tin
        visualizer.print_trajectory_info(traj)
        
        # Vẽ tĩnh
        visualizer.plot_static(traj, show_velocity=True, show_bounces=True)
        
        # Vẽ animated (uncomment để dùng)
        # visualizer.plot_animated(traj, interval=50)
        
        # Vẽ so sánh nhiều trajectories (uncomment để dùng)
        # visualizer.plot_comparison('final_win', 'left_to_right', num_trajectories=4)
