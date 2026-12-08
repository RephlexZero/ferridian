#version 330
#extension GL_ARB_separate_shader_objects : require

// The fragment half of the Sodium shadow casters: the same as
// core/ferridian_shadow.fsh, with Sodium's name for the block atlas.

uniform sampler2D u_BlockTex;
#define Sampler0 u_BlockTex

#include <ferridian:shadow_caster.glsl>
