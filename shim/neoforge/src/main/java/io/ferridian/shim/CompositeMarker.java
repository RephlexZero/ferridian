package io.ferridian.shim;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import io.ferridian.shim.contract.FerridianContract;
import io.ferridian.shim.contract.GamePassKind;
import io.ferridian.shim.packs.LayerControl;
import net.minecraft.client.Minecraft;
import net.neoforged.neoforge.client.event.RenderLevelStageEvent;

/**
 * Tells the Vulkan layer where the world ends, the same way the Fabric shim
 * does ({@code FerridianRenderer.markComposite}): an empty render pass on the
 * main target, labelled with the contract's composite anchor. 26.3 draws the
 * world in one pass, so without this the layer never finds the point to run
 * a pack's post chain. NeoForge posts {@link RenderLevelStageEvent.AfterLevel}
 * right before the hand and GUI, where Fabric's mixin injects. The camera
 * goes first, so the chain this marker starts reads this frame's.
 */
final class CompositeMarker {
    private static final String COMPOSITE_ANCHOR = FerridianContract.PASSES.stream()
            .filter(pass -> pass.kind() == GamePassKind.TRANSLUCENT)
            .findFirst()
            .orElseThrow()
            .gameAnchor();

    private CompositeMarker() {}

    static void onAfterLevel(RenderLevelStageEvent.AfterLevel event) {
        if (!LayerControl.isBound()) {
            return;
        }
        CameraPublisher.publishFrame();
        RenderTarget main = Minecraft.getInstance().gameRenderer.mainRenderTarget();
        if (main.getColorTextureView() == null || main.getDepthTextureView() == null) {
            return;
        }
        RenderPassDescriptor descriptor = RenderPassDescriptor.builder(() -> COMPOSITE_ANCHOR)
                .withColorAttachment(main.getColorTextureView())
                .withDepthAttachment(main.getDepthTextureView())
                .build();
        RenderSystem.getDevice().createCommandEncoder().createRenderPass(descriptor).close();
    }
}
