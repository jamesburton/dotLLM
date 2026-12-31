// Runtime-LoRA variant of the shared MoE router (#2143): adds the adapter's router-logit delta before the sigmoid.
#define ROUTE_DELTA 1
#define ROUTE_G 1   // layer-site DoRA (#2516)
#include "olala_moe_route.glsl"
