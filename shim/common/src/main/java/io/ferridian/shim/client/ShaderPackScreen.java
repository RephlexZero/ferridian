package io.ferridian.shim.client;

import com.mojang.blaze3d.Blaze3D;
import io.ferridian.shim.packs.ShaderPack;
import java.io.IOException;
import java.nio.file.Files;
import java.util.List;
import java.util.Optional;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.CycleButton;
import net.minecraft.client.gui.components.ObjectSelectionList;
import net.minecraft.client.gui.components.StringWidget;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.layouts.HeaderAndFooterLayout;
import net.minecraft.client.gui.layouts.LinearLayout;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.input.KeyEvent;
import net.minecraft.client.input.MouseButtonEvent;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;

/**
 * "Shader Packs…": every pack in {@code <game>/ferridian/packs/} (and the
 * dev pack a dev launch names), with its name, authors and description, and
 * what is wrong with it if anything is. Pick one and press Apply or Done to
 * switch to it without a restart; the toggle turns shaders off (vanilla).
 */
public final class ShaderPackScreen extends Screen {
    private static final int ROW_HEIGHT = 36;
    private static final int GRAY = 0xFF909090;
    private static final int RED = 0xFFFF5555;
    private static final int GREEN = 0xFF55FF55;

    private final Screen parent;
    private final HeaderAndFooterLayout layout = new HeaderAndFooterLayout(this, 44, 56);
    private PackList list;
    private ShaderPack pending;
    private boolean pendingEnabled;
    private CycleButton<Boolean> enabledButton;
    private Button optionsButton;

    public ShaderPackScreen(Screen parent) {
        super(Component.literal("Shader Packs"));
        this.parent = parent;
        ShaderPackManager manager = ShaderPackManager.INSTANCE;
        manager.rescan();
        pending = manager.selected();
        pendingEnabled = manager.enabled();
    }

    @Override
    protected void init() {
        ShaderPackManager manager = ShaderPackManager.INSTANCE;
        LinearLayout header = layout.addToHeader(LinearLayout.vertical().spacing(4));
        header.defaultCellSetting().alignHorizontallyCenter();
        header.addChild(new StringWidget(title, font));
        // A long failure scrolls rather than running off the screen.
        header.addChild(new StringWidget(statusLine(manager), font)
                .setMaxWidth(width - 40, StringWidget.TextOverflow.SCROLLING));

        list = layout.addToContents(new PackList(minecraft));

        LinearLayout footer = layout.addToFooter(LinearLayout.vertical().spacing(4));
        footer.defaultCellSetting().alignHorizontallyCenter();
        LinearLayout top = footer.addChild(LinearLayout.horizontal().spacing(8));
        enabledButton = top.addChild(CycleButton.onOffBuilder(pendingEnabled)
                .withTooltip(on -> Tooltip.create(Component.literal(
                        "Off runs the game's own (vanilla) shaders. Toggle in game with K.")))
                .create(0, 0, 100, 20, Component.literal("Shaders"), (button, on) -> pendingEnabled = on));
        optionsButton = top.addChild(Button.builder(Component.literal("Shader Options..."), button -> openOptions())
                .width(100).build());
        optionsButton.active = pending != null && !pending.options().isEmpty();
        top.addChild(Button.builder(Component.literal("Open Packs Folder"), button -> openFolder())
                .width(100)
                .tooltip(Tooltip.create(Component.literal(
                        "Drop a pack folder here (with pack.toml), then reopen this screen.")))
                .build());
        LinearLayout bottom = footer.addChild(LinearLayout.horizontal().spacing(8));
        bottom.addChild(Button.builder(Component.literal("Apply"), button -> apply()).width(150).build());
        bottom.addChild(Button.builder(CommonComponents.GUI_DONE, button -> onClose()).width(150).build());

        layout.visitWidgets(this::addRenderableWidget);
        repositionElements();
    }

    @Override
    protected void repositionElements() {
        layout.arrangeElements();
        if (list != null) {
            list.updateSize(width, layout);
        }
    }

    @Override
    public void onClose() {
        apply();
        minecraft.gui.setScreen(parent);
    }

    /** Switch to the highlighted pack and on/off state. Also the capture driver's way in. */
    public void apply() {
        ShaderPackManager manager = ShaderPackManager.INSTANCE;
        if (pendingEnabled && pending != null) {
            manager.select(pending);
        } else {
            manager.setEnabled(pendingEnabled);
        }
    }

    /** The on/off toggle, as a click would set it. */
    public void setShadersEnabled(boolean on) {
        pendingEnabled = on;
        enabledButton.setValue(on);
    }

    /** Highlight the pack called {@code idOrName}; false if there is none. */
    public boolean highlight(String idOrName) {
        for (PackList.Entry entry : list.children()) {
            if (entry.pack.id().equals(idOrName) || entry.pack.name().equals(idOrName)) {
                list.setSelected(entry);
                return true;
            }
        }
        return false;
    }

    private void openOptions() {
        apply();
        minecraft.gui.setScreen(new ShaderOptionsScreen(this));
    }

    private void openFolder() {
        try {
            Files.createDirectories(ShaderPackManager.INSTANCE.packsDirectory());
            Blaze3D.openPath(ShaderPackManager.INSTANCE.packsDirectory());
        } catch (IOException | RuntimeException error) {
            PlayerNotices.error("Cannot open the packs folder", error.getMessage());
        }
    }

    private static Component statusLine(ShaderPackManager manager) {
        Optional<String> compat = manager.compatibilityNotice();
        if (compat.isPresent()) {
            return Component.literal(compat.get()).withStyle(ChatFormatting.GOLD);
        }
        Optional<String> failure = manager.geometryFailure().or(manager::postFailure);
        if (failure.isPresent()) {
            String name = manager.selected() == null ? "The pack" : manager.selected().name();
            return Component.literal(name + " failed to load: running vanilla. " + failure.get())
                    .withStyle(ChatFormatting.RED);
        }
        if (!manager.enabled() || manager.selected() == null) {
            return Component.literal("Shaders are off").withStyle(ChatFormatting.GRAY);
        }
        return Component.literal("Running " + manager.selected().name()).withStyle(ChatFormatting.GRAY);
    }

    private final class PackList extends ObjectSelectionList<PackList.Entry> {
        PackList(Minecraft minecraft) {
            super(minecraft, ShaderPackScreen.this.width, layout.getContentHeight(), layout.getHeaderHeight(),
                    ROW_HEIGHT);
            for (ShaderPack pack : ShaderPackManager.INSTANCE.packs()) {
                Entry entry = new Entry(pack);
                addEntry(entry);
                if (pack == pending) {
                    setSelected(entry);
                }
            }
            if (getSelected() != null) {
                centerScrollOn(getSelected());
            }
        }

        @Override
        public int getRowWidth() {
            return Math.min(320, ShaderPackScreen.this.width - 40);
        }

        @Override
        public void setSelected(Entry entry) {
            super.setSelected(entry);
            if (entry != null && entry.pack != pending) {
                pending = entry.pack;
                pendingEnabled = true;
                if (enabledButton != null) {
                    enabledButton.setValue(true);
                    optionsButton.active = !pending.options().isEmpty();
                }
            }
        }

        final class Entry extends ObjectSelectionList.Entry<Entry> {
            private final ShaderPack pack;

            Entry(ShaderPack pack) {
                this.pack = pack;
            }

            @Override
            public void extractContent(GuiGraphicsExtractor graphics, int mouseX, int mouseY, boolean hovered,
                    float a) {
                Font font = ShaderPackScreen.this.font;
                int x = getContentX() + 2;
                int width = getContentWidth() - 4;
                int y = getContentY() + 1;
                ShaderPackManager manager = ShaderPackManager.INSTANCE;
                Optional<String> failure = manager.selected() == pack
                        ? manager.geometryFailure().or(manager::postFailure)
                        : Optional.empty();
                boolean running = manager.enabled() && manager.selected() == pack && failure.isEmpty();
                String title = pack.name() + (pack.version().isEmpty() ? "" : " " + pack.version())
                        + (pack.development() ? " (dev)" : "");
                graphics.text(font, fit(font, title, width - 60), x, y, 0xFFFFFFFF);
                if (running) {
                    String tag = "Active";
                    graphics.text(font, tag, x + width - font.width(tag), y, GREEN);
                }
                String byline = pack.authors().isEmpty() ? "" : "by " + String.join(", ", pack.authors());
                graphics.text(font, fit(font, byline, width), x, y + 11, GRAY);
                List<String> problems = new java.util.ArrayList<>(pack.problems());
                failure.ifPresent(message -> problems.add(0, message));
                String detail = problems.isEmpty() ? pack.description() : problems.get(0);
                graphics.text(font, fit(font, detail, width), x, y + 22, problems.isEmpty() ? GRAY : RED);
            }

            @Override
            public boolean mouseClicked(MouseButtonEvent event, boolean doubleClick) {
                PackList.this.setSelected(this);
                if (doubleClick) {
                    ShaderPackScreen.this.onClose();
                }
                return super.mouseClicked(event, doubleClick);
            }

            @Override
            public boolean keyPressed(KeyEvent event) {
                if (event.isSelection()) {
                    PackList.this.setSelected(this);
                    ShaderPackScreen.this.onClose();
                    return true;
                }
                return super.keyPressed(event);
            }

            @Override
            public Component getNarration() {
                return Component.literal(pack.name() + ". " + pack.description());
            }
        }
    }

    /** {@code text} cut to {@code width} pixels, with an ellipsis when it was cut. */
    static String fit(net.minecraft.client.gui.Font font, String text, int width) {
        if (font.width(text) <= width) {
            return text;
        }
        return font.plainSubstrByWidth(text, Math.max(0, width - font.width("..."))) + "...";
    }
}
