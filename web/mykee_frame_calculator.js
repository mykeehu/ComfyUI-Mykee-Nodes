/*
 * Mykee Video Frame Calculator - frontend.
 *
 * - Two of seconds / fps / frames are given, the third (the "calculate"
 *   combo) is calculated. Editing a field makes the least recently edited of
 *   the other two the calculated one; a connected field is never the
 *   calculated one while an unconnected field is left.
 * - The calculated field gets a "(calculated)" label and its value is updated
 *   live while the other two are typed (same maths as the backend).
 * - Frame rule: picking a preset fills frame_step / frame_offset; editing one
 *   of those switches the preset to "custom".
 * - The outputs describe the real clip (frames snapped to the rule, seconds /
 *   fps recalculated from it). The box at the bottom of the node shows them,
 *   and the frame count that was asked for when the rule moved it. When a
 *   source value comes through a connection it is not known in the browser,
 *   so the box shows the result of the last run instead.
 *
 * The box is a client-side only widget (never serialized, not a backend
 * input), so it cannot change the node's cache key.
 */
import { app } from "../../scripts/app.js";

const NODE_NAME = "MykeeVideoFrameCalculator";
const BOX_NAME = "frame_calc";
const STORE_KEY = "mykee_display";
const ORDER_KEY = "mykee_frame_calc_order"; // most recently edited first
const FIELDS = ["frames", "seconds", "fps"];
const MODE_WIDGET = "calculate";
const RULE_WIDGET = "frame_rule";
const STEP_WIDGET = "frame_step";
const OFFSET_WIDGET = "frame_offset";
const SNAP_WIDGET = "snap";
const CUSTOM = "custom";
const CALC_SUFFIX = " (calculated)";
const MIN_NODE_WIDTH = 290;
const BOX_HEIGHT_GUESS = 56;
const BOX_MARGIN = 6; // air under the box, inside the widget row
const DECIMALS = 3; // seconds / fps accept and show 3 decimals (23.976)

// ---- limits, presets + maths (keep in sync with nodes/mykee_frame_calculator.py)
const PRESETS = {
    "off": [0, 0],
    "4n+1 (Wan, HunyuanVideo)": [4, 1],
    "8n+1 (LTX-Video)": [8, 1],
    "17k+5 (MiniMax H3)": [17, 5],
};
const LIMITS = {
    seconds: [0.001, 86400],
    fps: [0.001, 1000],
    frames: [1, 100000000],
    frame_step: [0, 10000],
    frame_offset: [0, 10000],
};

function roundHalfUp(value) {
    return Math.floor(Math.round(value * 1e6) / 1e6 + 0.5);
}

function inRange(name, value) {
    const [low, high] = LIMITS[name];
    return Number.isFinite(value) && value >= low && value <= high;
}

function formatNumber(value) {
    const text = (Math.round(value * 1000) / 1000).toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
    return text === "" || text === "-0" ? "0" : text;
}

// [step, offset]; step 0 = no rule. null when the custom values are unusable.
function resolveRule(rule, step, offset) {
    if (Object.prototype.hasOwnProperty.call(PRESETS, rule)) [step, offset] = PRESETS[rule];
    else if (!inRange("frame_step", step) || !inRange("frame_offset", offset)) return null;
    step = Math.trunc(step);
    offset = Math.trunc(offset);
    return step <= 1 ? [0, 0] : [step, offset];
}

function snapFrames(raw, step, offset, snap) {
    const [minF, maxF] = LIMITS.frames;
    if (step <= 1) return Math.max(minF, Math.min(maxF, roundHalfUp(raw)));
    const kMin = offset >= minF ? 0 : Math.ceil((minF - offset) / step);
    const kMax = Math.floor((maxF - offset) / step);
    if (kMax < kMin) return null;
    let k = Math.round(((raw - offset) / step) * 1e6) / 1e6; // swallow float noise
    if (snap === "up") k = Math.ceil(k);
    else if (snap === "down") k = Math.floor(k);
    else k = Math.floor(k + 0.5);
    k = Math.max(kMin, Math.min(kMax, k));
    return step * k + offset;
}

// {seconds, fps, frames, requested} of the real clip, or null when a source is unusable.
function computeValues(seconds, fps, frames, mode, step, offset, snap) {
    let requested;
    if (mode === "frames") {
        if (!inRange("seconds", seconds) || !inRange("fps", fps)) return null;
        requested = seconds * fps;
        frames = snapFrames(requested, step, offset, snap);
        if (frames == null) return null;
        seconds = frames / fps;
    } else if (mode === "seconds") {
        if (!inRange("fps", fps) || !inRange("frames", frames)) return null;
        requested = roundHalfUp(frames);
        frames = snapFrames(requested, step, offset, snap);
        if (frames == null) return null;
        seconds = frames / fps;
    } else {
        if (!inRange("seconds", seconds) || !inRange("frames", frames)) return null;
        requested = roundHalfUp(frames);
        frames = snapFrames(requested, step, offset, snap);
        if (frames == null) return null;
        fps = frames / seconds;
    }
    return { seconds, fps, frames, requested };
}
// ---- end maths ------------------------------------------------------------------

function widget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function isLinked(node, name) {
    return !!node.inputs?.some((inp) => (inp.name === name || inp.widget?.name === name) && inp.link != null);
}

function currentMode(node) {
    const value = widget(node, MODE_WIDGET)?.value;
    return FIELDS.includes(value) ? value : "frames";
}

function editOrder(node) {
    const stored = node.properties?.[ORDER_KEY];
    const order = Array.isArray(stored) ? stored.filter((f) => FIELDS.includes(f)) : [];
    for (const f of ["seconds", "fps", "frames"]) if (!order.includes(f)) order.push(f);
    return order;
}

function touch(node, name) {
    const order = editOrder(node).filter((f) => f !== name);
    order.unshift(name);
    node.properties = node.properties || {};
    node.properties[ORDER_KEY] = order;
}

function setValue(node, name, value) {
    const w = widget(node, name);
    if (w && w.value !== value) w.value = value;
}

// The calculated field must not be the one just edited, and not a connected
// one while an unconnected field is left. The least recently edited wins.
function fixMode(node, justEdited = null) {
    const mode = currentMode(node);
    const bad = (f) => f === justEdited || isLinked(node, f);
    if (!bad(mode)) return;
    const order = editOrder(node);
    for (let i = order.length - 1; i >= 0; i--) {
        if (!bad(order[i])) return setValue(node, MODE_WIDGET, order[i]);
    }
    // Only connected fields (or the edited one) left: prefer an unconnected one.
    for (let i = order.length - 1; i >= 0; i--) {
        if (!isLinked(node, order[i])) return setValue(node, MODE_WIDGET, order[i]);
    }
}

// A preset fills frame_step / frame_offset (so the numbers show what it means).
function applyPreset(node) {
    const rule = widget(node, RULE_WIDGET)?.value;
    if (!Object.prototype.hasOwnProperty.call(PRESETS, rule)) return;
    const [step, offset] = PRESETS[rule];
    if (!isLinked(node, STEP_WIDGET)) setValue(node, STEP_WIDGET, step);
    if (!isLinked(node, OFFSET_WIDGET)) setValue(node, OFFSET_WIDGET, offset);
}

function currentRule(node) {
    const rule = widget(node, RULE_WIDGET)?.value;
    const custom = !Object.prototype.hasOwnProperty.call(PRESETS, rule);
    if (isLinked(node, RULE_WIDGET) || isLinked(node, SNAP_WIDGET)) return null;
    if (custom && (isLinked(node, STEP_WIDGET) || isLinked(node, OFFSET_WIDGET))) return null;
    return resolveRule(rule, Number(widget(node, STEP_WIDGET)?.value), Number(widget(node, OFFSET_WIDGET)?.value));
}

function ruleText(step, offset, snap) {
    return step ? `${step}k+${offset} ${snap}` : "no frame rule";
}

// Live result from the typed values, or null when something is connected.
function liveValues(node) {
    const mode = currentMode(node);
    if (FIELDS.filter((f) => f !== mode).some((f) => isLinked(node, f))) return null;
    const rule = currentRule(node);
    if (!rule) return null;
    const snap = widget(node, SNAP_WIDGET)?.value || "nearest";
    const v = (name) => Number(widget(node, name)?.value);
    const result = computeValues(v("seconds"), v("fps"), v("frames"), mode, rule[0], rule[1], snap);
    if (!result) return null;
    result.rule = ruleText(rule[0], rule[1], snap);
    return result;
}

function updateLabels(node) {
    const mode = currentMode(node);
    for (const f of FIELDS) {
        const w = widget(node, f);
        if (!w) continue;
        const label = f === mode ? f + CALC_SUFFIX : undefined;
        if (w.label !== label) w.label = label;
    }
}

// Writes the calculated value into its widget (only when it is typed, not connected).
function recompute(node) {
    updateLabels(node);
    const mode = currentMode(node);
    const live = liveValues(node);
    if (live && !isLinked(node, mode)) {
        let value = live[mode];
        if (mode !== "frames") value = Math.round(value * 10 ** DECIMALS) / 10 ** DECIMALS; // widget precision
        setValue(node, mode, value);
    }
    refreshBox(node);
    node.graph?.setDirtyCanvas?.(true, true);
}

// ---- last run ------------------------------------------------------------------
function lastRun(node) {
    const value = node.properties?.[STORE_KEY]?.[BOX_NAME];
    return value && typeof value === "object" ? value : null;
}

function rememberLastRun(node, value) {
    node.properties = node.properties || {};
    const store = node.properties[STORE_KEY] && typeof node.properties[STORE_KEY] === "object" ? node.properties[STORE_KEY] : {};
    store[BOX_NAME] = value;
    node.properties[STORE_KEY] = store;
}

// ---- result box --------------------------------------------------------------------
function createBox(node) {
    // The wrapper is the widget element (the frontend sizes it); the box inside
    // keeps its natural height, which is measured and sets the row height, so
    // it is never cut off and always has free space under it.
    const wrapper = document.createElement("div");
    wrapper.style.cssText = "box-sizing:border-box;width:100%;overflow:visible;pointer-events:none;";
    const box = document.createElement("div");
    box.style.cssText =
        "box-sizing:border-box;width:100%;display:flex;flex-direction:column;align-items:center;" +
        "justify-content:center;gap:4px;padding:8px 12px;border-radius:6px;" +
        "border:1px solid var(--border-color, #444);background:var(--comfy-input-bg, #222);" +
        "color:var(--input-text, #ddd);user-select:none;pointer-events:none;overflow:hidden;";
    const main = document.createElement("div");
    main.style.cssText = "font:600 14px/1.25 monospace;text-align:center;white-space:nowrap;";
    const sub = document.createElement("div");
    sub.style.cssText = "font:11px/1.3 sans-serif;opacity:0.6;text-align:center;";
    box.append(main, sub);
    wrapper.append(box);

    const state = { main, sub, shown: null, height: BOX_HEIGHT_GUESS + BOX_MARGIN };
    node._mykeeFrameCalc = state;
    const w = node.addDOMWidget(BOX_NAME, "mykee_frame_calc", wrapper, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => state.height,
        getMaxHeight: () => state.height,
    });
    w.serialize = false;

    // offsetHeight is in layout pixels (canvas zoom does not change it).
    if (typeof ResizeObserver !== "undefined") {
        const observer = new ResizeObserver(() => {
            const measured = box.offsetHeight;
            if (!measured) return; // not laid out (hidden tab, collapsed node)
            const wanted = measured + BOX_MARGIN;
            if (Math.abs(wanted - state.height) < 1) return;
            state.height = wanted;
            fitHeight(node);
        });
        observer.observe(box);
        const onRemoved = node.onRemoved;
        node.onRemoved = function () {
            observer.disconnect();
            return onRemoved?.apply(this, arguments);
        };
    }
}

function noteFor(rule, requested, frames) {
    const parts = [rule];
    if (requested !== String(frames)) parts.push(`asked ${requested} → ${frames} frames`);
    return parts.join(" · ");
}

function refreshBox(node) {
    const el = node._mykeeFrameCalc;
    if (!el) return;
    let text, note;
    const live = liveValues(node);
    if (live) {
        text = `${formatNumber(live.seconds)} s × ${formatNumber(live.fps)} fps = ${live.frames} frames`;
        note = `${currentMode(node)} calculated · ` + noteFor(live.rule, formatNumber(live.requested), live.frames);
    } else {
        const last = lastRun(node);
        if (last) {
            text = `${last.seconds} s × ${last.fps} fps = ${last.frames} frames`;
            note = "last run · " + noteFor(last.rule, last.requested, last.frames);
        } else {
            text = "–";
            note = "connected input - run to see the result";
        }
    }
    const key = text + "|" + note;
    if (el.shown === key) return;
    el.shown = key;
    // textContent only: values are shown as plain text, never as HTML
    el.main.textContent = text;
    el.sub.textContent = note;
}

// The node is always exactly as tall as its content; the width is the user's.
function fitHeight(node) {
    const size = node.computeSize?.();
    if (!size || !Number.isFinite(size[1])) return;
    node.setSize([Math.max(node.size[0], size[0], MIN_NODE_WIDTH), size[1]]);
    node.graph?.setDirtyCanvas?.(true, true);
}

// The frontend derives the decimals of a FLOAT from its step (fps: step 1 ->
// whole numbers only), which would round a typed 23.976 to 24. Force 3
// decimals on both float fields, whatever the frontend version derived.
function allowDecimals(node) {
    for (const name of ["seconds", "fps"]) {
        const w = widget(node, name);
        if (!w) continue;
        w.options = w.options || {};
        w.options.precision = DECIMALS;
        w.options.round = 1 / 10 ** DECIMALS;
    }
}

function hookCallback(node, name, after) {
    const w = widget(node, name);
    if (!w) return;
    const callback = w.callback;
    w.callback = function (...args) {
        const r = callback?.apply(this, args);
        after();
        return r;
    };
}

function asText(value) {
    return String(value ?? "–").slice(0, 64);
}

app.registerExtension({
    name: "Mykee.VideoFrameCalculator",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = onNodeCreated?.apply(this, arguments);
            allowDecimals(this);
            createBox(this);
            // A user edit (typing, arrows, dragging) calls the callback; values
            // written by recompute() / applyPreset() do not, so there is no loop.
            for (const f of FIELDS) {
                hookCallback(this, f, () => {
                    touch(this, f);
                    fixMode(this, f);
                    recompute(this);
                });
            }
            hookCallback(this, MODE_WIDGET, () => {
                fixMode(this);
                recompute(this);
            });
            hookCallback(this, RULE_WIDGET, () => {
                applyPreset(this);
                recompute(this);
            });
            for (const name of [STEP_WIDGET, OFFSET_WIDGET]) {
                hookCallback(this, name, () => {
                    setValue(this, RULE_WIDGET, CUSTOM);
                    recompute(this);
                });
            }
            hookCallback(this, SNAP_WIDGET, () => recompute(this));
            recompute(this);
            // ComfyUI may still apply its own size after onNodeCreated - fit again.
            setTimeout(() => fitHeight(this), 0);
            return ret;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const ret = onConfigure?.apply(this, arguments);
            // Widget values, properties and links are restored by now.
            setTimeout(() => {
                fixMode(this);
                applyPreset(this);
                recompute(this);
                fitHeight(this); // keeps the saved width, drops a stale saved height
            }, 50);
            return ret;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const ret = onConnectionsChange?.apply(this, arguments);
            // Link state is final after the event; let it settle first.
            setTimeout(() => {
                fixMode(this);
                recompute(this);
                fitHeight(this);
            }, 0);
            return ret;
        };

        // A height change by hand is undone: the content decides the height.
        const onResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function (size) {
            const ret = onResize?.apply(this, arguments);
            const wanted = this.computeSize?.();
            if (size && wanted && Number.isFinite(wanted[1])) size[1] = wanted[1];
            return ret;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const values = message?.[BOX_NAME];
            if (!Array.isArray(values) || !values.length || typeof values[0] !== "object") return;
            const v = values[0];
            rememberLastRun(this, {
                seconds: asText(v.seconds),
                fps: asText(v.fps),
                frames: asText(v.frames),
                rule: asText(v.rule),
                requested: asText(v.requested),
            });
            refreshBox(this);
            this.graph?.setDirtyCanvas?.(true, true);
        };
    },
});
