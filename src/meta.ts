// meta.json written by tools/prep_web.py
export interface Runway { centre: [number, number]; axis: [number, number]; half_length: number; half_width: number; num_a: number; num_b: number }
export interface TreeVariant {
  name: string; kind: string; form: string; height_m: number; crown_radius_m: number;
  /** radius of the disc the mesh covers seen from above (tools/canopy_maps.py); lidar trees are sized by it */
  crown_cover_radius_m?: number;
  /** mean linear luma of the variant's leaf atlas (tools/canopy_maps.py); species are evened out with it (4.8) */
  leaf_lum_lin?: number; leaf_rgb_lin?: number[];
  crown_centre_m: number[]; crown_radii_m: number[]; lods: string[]; atlas: string; count: number;
  crown_transmittance?: number;   // share of sunlight through the foliage in the shadow pass (6B.0; needle crowns)
  canopy_scatter?: number;        // multiple scattering inside the crown relative to the broadleaf default (1)
}
export interface Preset { pos: [number, number, number]; target: [number, number, number]; fov: number }
export interface Meta {
  aoi: string;
  bounds: { minx: number; miny: number; maxx: number; maxy: number };
  size_m: [number, number];
  height: { samples: number; resolution_m: number; offset_m: number; scale_m: number; min_m: number; max_m: number };
  water_level_m: number | null;
  tones: { road: number[]; lot: number[]; concrete: number[]; grass: number[]; water: number[] };
  ground_grade: { gamma: number; saturation: number; gain: number };
  runways: Runway[];
  sun: [number, number, number];
  presets: Record<string, Preset>;
  trees: { count: number; stride_floats: number; fields: string[]; variants: TreeVariant[] };
  has: Record<string, boolean>;
}
