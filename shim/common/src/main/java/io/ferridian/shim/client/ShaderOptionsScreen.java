package io.ferridian.shim.client;

import io.ferridian.shim.packs.LayerControl;
import io.ferridian.shim.packs.OptionValues;
import io.ferridian.shim.packs.PackOption;
import io.ferridian.shim.packs.ShaderPack;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.client.gui.components.AbstractWidget;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.CycleButton;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.layouts.LinearLayout;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;

/**
 * The selected pack's options, generated from its {@code settings.glsl}
 * {@code #define}s and {@code pack.toml} {@code [[constant]]}s (see the pack
 * author docs, "Options menu"): sliders, toggles and choice buttons, grouped
 * into the pack's screens, with its Low/Medium/High/Ultra profiles on top.
 *
 * <p>Post-processing constants preview live while a slider moves (they are
 * push constants, nothing rebuilds). {@code #define}s apply on Apply or Done
 * with one resource reload. Done and Esc keep the changes and save them to
 * the pack's options file.
 */
public final class ShaderOptionsScreen extends OptionsSubScreen {
    private static final String CUSTOM = "Custom";
    /** {@link #drive}'s name for the profile button. */
    public static final String PROFILE = "@profile";

    private final Screen packScreen;
    private final ShaderPack pack;
    private final OptionValues working;
    /** The sub-screen shown, or null for the pack's main page. */
    private final String page;
    private final Map<String, Consumer<String>> drivers = new LinkedHashMap<>();

    /** The main page for the running pack, starting from its saved values. */
    public ShaderOptionsScreen(Screen parent) {
        this(parent, ShaderPackManager.INSTANCE.selected(), ShaderPackManager.INSTANCE.values(), null);
    }

    private ShaderOptionsScreen(Screen parent, ShaderPack pack, OptionValues working, String page) {
        super(parent, Minecraft.getInstance().options, title(pack, page));
        this.packScreen = parent;
        this.pack = pack;
        this.working = working;
        this.page = page;
    }

    private static Component title(ShaderPack pack, String page) {
        String name = pack == null ? "Shader Options" : pack.name() + " Options";
        return Component.literal(page == null ? name : name + " - " + page);
    }

    @Override
    protected void addOptions() {
        if (list == null) {
            return;
        }
        if (pack == null) {
            list.addHeader(Component.literal("No shader pack is selected").withStyle(ChatFormatting.GRAY));
            return;
        }
        // Only what can take effect in this game: no #defines without the
        // geometry stage, no post constants without the layer.
        List<PackOption> visible = pack.options().stream().filter(ShaderPackManager.INSTANCE::canApply).toList();
        List<String> screens = pack.screens().stream()
                .filter(screen -> visible.stream().anyMatch(o -> o.screen().equals(screen)))
                .toList();
        List<AbstractWidget> row = new ArrayList<>();
        if (page == null) {
            if (!pack.profiles().isEmpty() && !visible.isEmpty()) {
                list.addBig(profileButton());
            }
            for (String screen : screens) {
                row.add(Button.builder(Component.literal(screen + "..."), button -> openPage(screen))
                        .width(150).build());
            }
            if (!row.isEmpty()) {
                list.addSmall(row);
                row = new ArrayList<>();
            }
        }
        String wanted = page == null ? "" : page;
        List<PackOption> options = visible.stream().filter(o -> o.screen().equals(wanted)).toList();
        if (page == null && !options.isEmpty() && !screens.isEmpty()) {
            list.addHeader(Component.literal("Other"));
        }
        for (PackOption option : options) {
            row.add(widget(option));
        }
        if (!row.isEmpty()) {
            list.addSmall(row);
        }
        if (page == null && visible.isEmpty()) {
            list.addHeader(Component.literal(pack.options().isEmpty()
                            ? "This pack has no options"
                            : "None of this pack's options apply here (see the compatibility notes)")
                    .withStyle(ChatFormatting.GRAY));
        }
    }

    @Override
    protected void addFooter() {
        LinearLayout footer = layout.addToFooter(LinearLayout.horizontal().spacing(8));
        footer.addChild(Button.builder(Component.literal(page == null ? "Reset All" : "Reset Page"), button -> reset())
                .width(98)
                .tooltip(Tooltip.create(Component.literal("Back to the pack's defaults.")))
                .build());
        footer.addChild(Button.builder(Component.literal("Apply"), button -> apply()).width(98).build());
        footer.addChild(Button.builder(CommonComponents.GUI_DONE, button -> onClose()).width(98).build());
    }

    @Override
    public void onClose() {
        if (page != null) {
            minecraft.gui.setScreen(new ShaderOptionsScreen(packScreen, pack, working, null));
            return;
        }
        apply();
        minecraft.gui.setScreen(lastScreen);
    }

    // ------------------------------------------------- also the capture driver's way in

    /** Apply the edited values (constants live, defines by one reload). */
    public void apply() {
        if (pack != null) {
            ShaderPackManager.INSTANCE.applyValues(working);
        }
    }

    /** Open one of the pack's sub-screens, keeping the edits made so far. */
    public void openPage(String screen) {
        // A capture flag can't hold spaces: "Sky_and_Clouds" names the
        // "Sky and Clouds" page, unless the pack has a page by the literal name.
        if (pack != null && !pack.screens().contains(screen) && pack.screens().contains(screen.replace('_', ' '))) {
            screen = screen.replace('_', ' ');
        }
        minecraft.gui.setScreen(new ShaderOptionsScreen(packScreen, pack, working, screen));
    }

    /** The page {@code optionId} lives on ("" = main page), or null if the pack has no such option. */
    public String pageOf(String optionId) {
        return pack == null ? null : pack.option(optionId).map(PackOption::screen).orElse(null);
    }

    /** Move {@code optionId}'s widget on this page to {@code value}, as a click or drag would. */
    public boolean drive(String optionId, String value) {
        Consumer<String> driver = drivers.get(optionId);
        if (driver == null) {
            return false;
        }
        driver.accept(value);
        return true;
    }

    // ------------------------------------------------------------- widgets

    private AbstractWidget profileButton() {
        List<String> names = new ArrayList<>(pack.profiles().keySet());
        names.add(CUSTOM);
        String current = working.matchingProfile(pack);
        CycleButton<String> button = CycleButton.<String>builder(Component::literal, current == null ? CUSTOM : current)
                .withValues(names)
                .withTooltip(name -> Tooltip.create(Component.literal(CUSTOM.equals(name)
                        ? "Your own settings. Pick a profile to start from a preset."
                        : "Sets every option to the pack's " + name + " preset.")))
                .create(0, 0, 310, 20, Component.literal("Profile"), (b, name) -> selectProfile(name));
        drivers.put(PROFILE, name -> {
            button.setValue(name);
            selectProfile(name);
        });
        return button;
    }

    private void selectProfile(String name) {
        if (!CUSTOM.equals(name) && pack.profiles().containsKey(name)) {
            working.applyProfile(pack, name);
            changed();
            // Every widget's value moved: show them afresh.
            minecraft.gui.setScreen(new ShaderOptionsScreen(packScreen, pack, working, page));
        }
    }

    /** In a world, keep it sharp behind the menu: the point is to watch it change. */
    @Override
    protected void extractBlurredBackground(GuiGraphicsExtractor graphics) {
        if (minecraft.level == null) {
            super.extractBlurredBackground(graphics);
        }
    }

    private AbstractWidget widget(PackOption option) {
        Tooltip tooltip = tooltip(option);
        AbstractWidget widget = switch (option.kind()) {
            case SLIDER -> {
                OptionSlider slider = new OptionSlider(option);
                drivers.put(option.id(), slider::drive);
                yield slider;
            }
            case TOGGLE -> {
                CycleButton<Boolean> toggle = CycleButton.onOffBuilder(PackOption.isOn(working.get(option)))
                        .create(0, 0, 150, 20, Component.literal(option.label()), (button, on) -> {
                            working.set(option, option.toggleValue(on));
                            changed(option);
                        });
                drivers.put(option.id(), value -> {
                    toggle.setValue(PackOption.isOn(value));
                    working.set(option, option.toggleValue(PackOption.isOn(value)));
                    changed(option);
                });
                yield toggle;
            }
            case CHOICE -> {
                CycleButton<String> choice = CycleButton.<String>builder(
                                v -> Component.literal(option.display(v)), working.get(option))
                        .withValues(option.choices())
                        .create(0, 0, 150, 20, Component.literal(option.label()), (button, value) -> {
                            working.set(option, value);
                            changed(option);
                        });
                drivers.put(option.id(), value -> {
                    choice.setValue(value);
                    working.set(option, value);
                    changed(option);
                });
                yield choice;
            }
        };
        widget.setTooltip(tooltip);
        return widget;
    }

    private Tooltip tooltip(PackOption option) {
        StringBuilder text = new StringBuilder();
        if (!option.description().isEmpty()) {
            text.append(option.description()).append("\n\n");
        }
        text.append("Default: ").append(option.display(option.defaultValue()));
        if (option.source() == PackOption.Source.POST_CONSTANT) {
            text.append("\nChanges show at once.");
        } else if (pack.geometryReads(option.id())) {
            text.append("\nApplies on Apply or Done (reloads shaders).");
        } else {
            text.append("\nApplies on Apply or Done.");
        }
        return Tooltip.create(Component.literal(text.toString()));
    }

    private void reset() {
        if (page == null) {
            working.reset();
        } else {
            pack.options().stream().filter(o -> o.screen().equals(page))
                    .forEach(o -> working.set(o, o.defaultValue()));
        }
        changed();
        minecraft.gui.setScreen(new ShaderOptionsScreen(packScreen, pack, working, page));
    }

    private void changed(PackOption option) {
        if (option.source() == PackOption.Source.POST_CONSTANT) {
            changed();
        }
    }

    /** Preview post-processing constants live; defines wait for Apply. */
    private void changed() {
        LayerControl.setConstants(working.changed(pack, PackOption.Source.POST_CONSTANT));
    }

    private final class OptionSlider extends AbstractSliderButton {
        private final PackOption option;

        OptionSlider(PackOption option) {
            super(0, 0, 150, 20, Component.empty(), option.fraction(working.get(option)));
            this.option = option;
            updateMessage();
        }

        void drive(String value) {
            setValue(option.fraction(option.sanitize(value)));
        }

        @Override
        protected void updateMessage() {
            setMessage(Component.literal(option.label() + ": " + option.display(working.get(option))));
        }

        @Override
        protected void applyValue() {
            working.set(option, option.format(option.min() + value * (option.max() - option.min())));
            changed(option);
        }
    }
}
