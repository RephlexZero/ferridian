package io.ferridian.shim;

import com.terraformersmc.modmenu.api.ConfigScreenFactory;
import com.terraformersmc.modmenu.api.ModMenuApi;
import io.ferridian.shim.client.ShaderPackScreen;

/** Mod Menu's "configure" button opens the shader pack screen. Loaded only when Mod Menu is. */
public final class ModMenuEntry implements ModMenuApi {
    @Override
    public ConfigScreenFactory<?> getModConfigScreenFactory() {
        return ShaderPackScreen::new;
    }
}
