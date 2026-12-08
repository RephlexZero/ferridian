package io.ferridian.shim.mixin;

import io.ferridian.shim.client.ShaderPackScreen;
import net.minecraft.client.Options;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import net.minecraft.client.gui.screens.options.VideoSettingsScreen;
import net.minecraft.network.chat.Component;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** "Shader Packs..." at the top of Video Settings, where Iris puts it. */
@Mixin(VideoSettingsScreen.class)
public abstract class VideoSettingsScreenMixin extends OptionsSubScreen {
    private VideoSettingsScreenMixin(Screen lastScreen, Options options, Component title) {
        super(lastScreen, options, title);
    }

    @Inject(method = "addOptions", at = @At("HEAD"))
    private void ferridian$shaderPacksButton(CallbackInfo ci) {
        if (list != null) {
            list.addBig(Button.builder(Component.literal("Shader Packs..."),
                            button -> minecraft.gui.setScreen(new ShaderPackScreen(this)))
                    .build());
        }
    }
}
