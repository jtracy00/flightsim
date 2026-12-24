// Where each live display lives in the display canvas (px). Shared by geometry (uvs) and displays (drawing).
export const DISP_W = 2048, DISP_H = 1024;
export type Rect = [number, number, number, number];
export const DISP: Record<string, Rect> = {
  LDDI: [0, 0, 512, 512],
  RDDI: [512, 0, 512, 512],
  MPCD: [1024, 0, 512, 512],
  UFC_SP: [1536, 0, 512, 96],
  UFC_O1: [1536, 100, 300, 64], UFC_O2: [1536, 170, 300, 64], UFC_O3: [1536, 240, 300, 64],
  UFC_O4: [1536, 310, 300, 64], UFC_O5: [1536, 380, 300, 64],
  UFC_C1: [1536, 460, 120, 80], UFC_C2: [1700, 460, 120, 80],
  IFEI: [1536, 560, 384, 460],
  ATT: [0, 512, 256, 256], ASI: [256, 512, 256, 256], ALT: [512, 512, 256, 256], VSI: [768, 512, 256, 256],
  BRK: [1024, 512, 256, 256], CLK: [1280, 512, 256, 256],
};
export const HUD_PX = 1024;
/** HUD symbology canvas: angular, centred on azimuth 0 / elevation HUD_EL0, HUD_SPAN degrees across */
export const HUD_SPAN = 28, HUD_EL0 = -4.5;
export const dispUV = (k: string): [number, number, number, number] => {
  const [x, y, w, h] = DISP[k];
  return [x / DISP_W, y / DISP_H, (x + w) / DISP_W, (y + h) / DISP_H];
};
