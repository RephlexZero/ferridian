package io.ferridian.shim.mixin;

import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import io.ferridian.shim.render.FerridianRenderer;
import io.ferridian.shim.render.PbrAtlases;
import io.ferridian.shim.render.BlockLights;
import io.ferridian.shim.render.SceneCopy;
import java.util.Map;
import java.util.Optional;
import net.minecraft.resources.Identifier;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * World pipelines get the Ferridian bind group and a {@code FERRIDIAN}
 * define, so a pack's core-shader overrides can read the sun, the shadow map
 * and the real camera, and the same GLSL still compiles where they are absent.
 * The translucent terrain pipelines additionally get the opaque scene's
 * colour and depth ({@link SceneCopy}) and a {@code FERRIDIAN_SCENE} define,
 * the End sky a {@code FERRIDIAN_END_SKY} define, and rain and snow a
 * {@code FERRIDIAN_WEATHER} define.
 */
@Mixin(RenderPipeline.Builder.class)
public abstract class RenderPipelineBuilderMixin {
    @Shadow
    @Final
    private Map<ShaderType, Identifier> shaders;

    @Shadow
    private Optional<Identifier> location;

    @Inject(method = "build", at = @At("HEAD"))
    private void ferridian$extend(CallbackInfoReturnable<RenderPipeline> cir) {
        Identifier vertex = shaders.get(ShaderType.VERTEX);
        if (vertex != null && FerridianRenderer.EXTENDED_SHADERS.contains(vertex.toString())) {
            RenderPipeline.Builder self = (RenderPipeline.Builder) (Object) this;
            self.withBindGroupLayout(FerridianRenderer.LAYOUT);
            self.withShaderDefine("FERRIDIAN");
            // The End's sky box shares core/position_tex_color with the GUI;
            // this tells a pack's override which of the two it is drawing.
            if (location.isPresent() && FerridianRenderer.END_SKY_PIPELINE.equals(location.get().toString())) {
                self.withShaderDefine(FerridianRenderer.END_SKY_DEFINE);
            }
            // Likewise rain and snow share core/particle with every particle.
            if (location.isPresent() && FerridianRenderer.isWeatherPipeline(location.get())) {
                self.withShaderDefine(FerridianRenderer.WEATHER_DEFINE);
            }
            // Translucent terrain also sees the opaque scene behind it.
            // Sodium names its terrain pipelines after vanilla's, in its own
            // namespace.
            String pipeline = location.map(l -> "sodium".equals(l.getNamespace())
                            ? "minecraft:" + l.getPath()
                            : l.toString())
                    .orElse("");
            if (SceneCopy.ENABLED && SceneCopy.PIPELINES.contains(pipeline)) {
                self.withBindGroupLayout(SceneCopy.LAYOUT);
                self.withShaderDefine(SceneCopy.DEFINE);
            }
            // Terrain samples the block atlas's labPBR companions.
            if (PbrAtlases.ENABLED && PbrAtlases.TERRAIN_SHADERS.contains(vertex.toString())) {
                self.withBindGroupLayout(PbrAtlases.LAYOUT);
                self.withShaderDefine(PbrAtlases.DEFINE);
            }
            // Terrain, and the models lit like it, colour block light by the
            // emitters around them.
            if (BlockLights.ENABLED && BlockLights.SHADERS.contains(vertex.toString())) {
                self.withBindGroupLayout(BlockLights.LAYOUT);
                self.withShaderDefine(BlockLights.DEFINE);
            }
        }
    }
}
