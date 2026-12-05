// The entries of `by_hash::STRIPPED_GONE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // What in the console code asks for it is the same in each: an `s_cbranch_execz` that the
    // console takes when no lane of the wave is left, in front of scalar code. The console then
    // runs none of it; the stripped form, which needs every lane at the group barriers of its
    // exchanges, walked it with the wave's scalars as they were: scalar loads at offsets taken from
    // registers or from loaded records the console never reads (CS_Tree_BatchCull: 0x58 loads the
    // group's record offset into s88 before the test at 0x78-0x7c, and behind it 0x84.. loads at
    // s88 + 52 and + 40 and 0x124-0x128 picks a descriptor by a loaded index), and loops on those
    // values to the translation's limit of 4,096 iterations a loop
    // (CS_ProjDecalReduceClassification_Vectorized: the loop 0x14d8-0x1680, left only by the tests
    // at 0x1624 / 0x1644 behind its body). The offsets are the first branch each program has left
    // out. CS_TV_Tiled (not its first): the skip at 0x2da8, taken when no lane of the march is
    // the tile's max lane, in front of the `v_readfirstlane_b32` at 0x2e1c / 0x2e20 and the loop
    // 0x2e60-0x2eb4, whose exit test at 0x2e8c lies behind the `s_cbranch_execz` at 0x2e6c; a
    // wave with no lane that walked it could go round to the limit and leave the program before
    // its stores at 0x3814-0x382c.
    0xe75ab410050ae3e0, // CSVegetationPtFxOBBGpuSpawn (without skips; 4 branches left out)
    0x5c6224a6bc3a4066, // CS_AlphaTransmissionDepthTileGenerationMip1 (without early-outs; 3 branches left out)
    0x9bdd33d77fb8ca0f, // CS_AlphaTransmissionDepthTileGenerationMip25 (without early-outs; 3 branches left out)
    0xe24dff38794241ab, // CS_AmbientMapSkyClassified16 (without skips; 5 branches left out)
    0x78c04f8d197a2904, // CS_AmbientMapSkyClassified32 (without skips; 6 branches left out)
    0xeae3498e6553afa8, // CS_CalcRasterClassificationListCounts (without skips; 8 branches left out)
    0x058b0f6379a8e312, // CS_ComputeFeedbackList (without early-outs; 2 branches left out)
    0x5b2ce592c3a5dd09, // CS_DensityShadowMapMips (without skips; 3 branches left out)
    0xa1f6cdf8874960a9, // CS_DistanceWindowEmissivesCulling (without early-outs; 3 branches left out)
    0xf8f50ab85e7b10bb, // CS_DrawBatch (without skips; 18 branches left out)
    0xdf3cf10a274e26ca, // CS_Emit_Static_Cylinder (without skips; 10 branches left out)
    0x92c12c7a7d607a9a, // CS_GenBlurArgs (without skips; 4 branches left out)
    0x7c4002c5baa28f33, // CS_GenerateNonPowerOfTwoAlongYMips (without skips; 4 branches left out)
    0x647443e8b7b68415, // CS_GeneratePowerOfTwoMips (without skips; 4 branches left out)
    0x9d1d228b02e56a96, // CS_GenerateRayBinOffsets (without skips; 13 branches left out)
    0x2809db6c31de483d, // CS_GenerateRayBinOffsets (without skips; 13 branches left out)
    0xdd411d22d78b3625, // CS_GenerateRayBins (without skips; 4 branches left out)
    0xbfad8c6743ac5977, // CS_HairTileClassify (without early-outs; 3 branches left out)
    0xe07a678d3f79d4cd, // CS_IrradianceCache_RegisterAllocationRequests (without skips; 6 branches left out)
    0xe798cc38df9dabc0, // CS_LightMapPropagate (without skips; 3 branches left out)
    0x119ee96f602f1668, // CS_MergeQuads (without early-outs; 2 branches left out)
    0x14264103296aa43a, // CS_Primary_RegisterAllocationRequests (without skips; 6 branches left out)
    0x0e90505eff274aa4, // CS_ProjDecalClassify (without skips; 3 branches left out)
    0x1f1fbd86759b3da2, // CS_ProjDecalReduceClassification_Scalarized (without skips, scalars followed; 24 branches left out)
    0xb96880482a17f632, // CS_ProjDecalReduceClassification_Vectorized (without early-outs; 2 branches left out)
    0x03e3e26783a5799b, // CS_RayBudgeting_Cull_RayBinning (without early-outs; 3 branches left out)
    0xd2b169b82f67ec5b, // CS_RayPrePass_Alpha (without skips, scalars followed; 20 branches left out)
    0x7168dd781ca7efb9, // CS_RayPrePass_Opaque_SSR (without skips; 54 branches left out)
    0xd7db57731ada919b, // CS_ShadowRenderTiledCascadesAlphaPPPC (without skips, scalars followed; 316 branches left out)
    0xab5455fc6abb804f, // CS_ShadowRenderTiledCascadesAlpha (without skips, scalars followed; 163 branches left out)
    0x191ecaed66eea3b1, // CS_ShadowRenderTiledCascades (without skips, scalars followed; 161 branches left out)
    0x31d703207b51549a, // CS_ShadowRenderTiledMiscAlpha (without skips, scalars followed; 155 branches left out)
    0x56f3bf2d9388e5a7, // CS_ShadowRenderTiledMiscCBPPPC (without skips, scalars followed; 280 branches left out)
    0x804b342cb4b9d1e9, // CS_ShadowRenderTiledMiscCB (without skips, scalars followed; 145 branches left out)
    0xabd7a22106898c66, // CS_ShadowRenderTiledMiscHairAlphaPPPC (without skips, scalars followed; 300 branches left out)
    0x1d44a723bdebbf27, // CS_ShadowRenderTiledMiscHairAlpha (without skips, scalars followed; 155 branches left out)
    0xb4b0427232707598, // CS_ShadowRenderTiledMiscHairPPPC (without skips, scalars followed; 296 branches left out)
    0x240cb516c1af0bc3, // CS_ShadowRenderTiledMiscHair (without skips, scalars followed; 153 branches left out)
    0x466ec41d3f9d24c0, // CS_ShadowRenderTiledMiscPPPC (without skips, scalars followed; 280 branches left out)
    0x65de113e23fa4fdd, // CS_ShadowRenderTiledMisc (without skips, scalars followed; 145 branches left out)
    0x0c028454b58543f0, // CS_ShadowUnifiedClearRaster (without skips; 5 branches left out)
    0xa1bf269d5b19f025, // CS_SortRayTiles (without skips; 6 branches left out)
    0x5dc3b25986622949, // CS_TV_Tiled (wave-wide branches (last resort), without skips, scalars followed; 36 branches left out)
    0x2b17036bf3a1d615, // CS_TileClassificationNeighborhood3x3 (without skips; 5 branches left out)
    0xf8a6133bfedc5759, // CS_TileClassificationNeighborhoodBoundary (without early-outs; 2 branches left out)
    0xb22a16a178976e1b, // CS_TransposeVecMatMulAlignedOperation (without early-outs; 6 branches left out)
    0x89d08e561897d4e5, // CS_Tree_BatchCull_ImposterOnly (local waves (idiom), without early-outs; 2 branches left out)
    0x55679a0547649d0b, // CS_Tree_BatchCull (local waves (idiom), without early-outs; 2 branches left out)
    0x369cbe906ea72764, // CS_Visibility (wave-wide branches (last resort); 5 branches left out)
    0xb8f3f7979d6bbc50, // CS_WriteRasterClassificationResults (without skips; 8 branches left out)
    0xc9da71da40af2e28, // ptfx_CS_PreRenderSprite (without skips; 16 branches left out)
]
