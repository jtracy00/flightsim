// Free-flight camera (ENU, z up). Positions are kept in float64 on the CPU; the GPU only ever sees
// positions relative to the camera, so precision holds anywhere in a large world.
import { mat4 } from "wgpu-matrix";

export type V3 = [number, number, number];
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a: V3): V3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

export class Camera {
  pos: V3 = [0, 0, 500];
  yaw = 0;    // radians, 0 = looking north (+y), positive turns toward east
  pitch = 0;  // radians, positive up
  fovY = (50 * Math.PI) / 180;
  near = 0.5;
  aspect = 16 / 9;
  speed = 60;
  private keys = new Set<string>();
  private dragging = false;

  /** explicit orientation (forward, right, up) overriding yaw/pitch: lets a camera roll (cockpit view) */
  basis?: { f: V3; r: V3; u: V3 };
  get forward(): V3 {
    if (this.basis) return this.basis.f;
    const cp = Math.cos(this.pitch);
    return [Math.sin(this.yaw) * cp, Math.cos(this.yaw) * cp, Math.sin(this.pitch)];
  }
  get right(): V3 { return this.basis ? this.basis.r : norm(cross(this.forward, [0, 0, 1])); }
  get up(): V3 { return this.basis ? this.basis.u : cross(this.right, this.forward); }

  lookAt(pos: V3, target: V3) {
    this.basis = undefined;
    this.pos = [...pos];
    const d = norm(sub(target, pos));
    this.pitch = Math.asin(Math.max(-1, Math.min(1, d[2])));
    this.yaw = Math.atan2(d[0], d[1]);
  }
  /** Unreal-style horizontal field of view in degrees. */
  setHorizontalFov(deg: number) {
    this.fovY = 2 * Math.atan(Math.tan((deg * Math.PI) / 360) / this.aspect);
  }

  /** View-projection with the camera at the origin (camera-relative), reversed-Z, infinite far plane. */
  viewProj(): Float32Array {
    const f = this.forward, r = this.right, u = this.up;
    const view = new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, 0, 0, 0, 1]);
    const t = 1 / Math.tan(this.fovY / 2);
    const proj = new Float32Array([t / this.aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, 0, -1, 0, 0, this.near, 0]);
    return mat4.multiply(proj, view) as Float32Array;
  }

  /** grab pointer lock while dragging (free camera); off in flight, where the cockpit needs the cursor */
  lockPointer = true;
  attach(el: HTMLElement) {
    window.addEventListener("keydown", (e) => { if (!(e.target instanceof HTMLInputElement)) this.keys.add(e.code); });
    window.addEventListener("keyup", (e) => this.keys.delete(e.code));
    window.addEventListener("blur", () => this.keys.clear());
    el.addEventListener("mousedown", () => { this.dragging = true; if (this.lockPointer) el.requestPointerLock?.()?.catch?.(() => {}); });
    window.addEventListener("mouseup", () => { this.dragging = false; if (document.pointerLockElement) document.exitPointerLock(); });
    window.addEventListener("mousemove", (e) => {
      if (!this.dragging) return;
      const k = 0.0025 * (this.fovY / 0.9);
      this.yaw += e.movementX * k;
      this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch - e.movementY * k));
    });
    el.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.speed = Math.max(2, Math.min(3000, this.speed * (e.deltaY > 0 ? 0.8 : 1.25)));
    }, { passive: false });
  }

  update(dt: number) {
    const k = this.keys;
    const s = this.speed * (k.has("ShiftLeft") || k.has("ShiftRight") ? 5 : 1) * dt;
    const f = this.forward, r = this.right;
    let m: V3 = [0, 0, 0];
    if (k.has("KeyW")) m = add(m, f);
    if (k.has("KeyS")) m = sub(m, f);
    if (k.has("KeyD")) m = add(m, r);
    if (k.has("KeyA")) m = sub(m, r);
    if (k.has("KeyE")) m = add(m, [0, 0, 1]);
    if (k.has("KeyQ")) m = sub(m, [0, 0, 1]);
    this.pos = add(this.pos, scale(m, s));
  }
}
