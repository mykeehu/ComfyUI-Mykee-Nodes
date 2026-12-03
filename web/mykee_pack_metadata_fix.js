/*
 * Mykee pack metadata fix - frontend.
 *
 * Why this exists:
 * ComfyUI-Manager's "Comfy.CustomNodesManager.WorkflowMetadata" extension
 * stamps node-pack metadata onto every custom node when it is created:
 *
 *     if (cnr_id) nodeProperties.cnr_id = cnr_id;
 *     else nodeProperties.aux_id = aux_id;
 *
 * For a pack that is neither installed from the Comfy Registry nor a git
 * clone with a GitHub remote (e.g. installed from a zip), the Manager reports
 * aux_id as null, so every node of this pack ends up with
 * properties.aux_id === null.
 *
 * Recent ComfyUI frontends validate pasted clipboard data against the
 * workflow schema, where aux_id / cnr_id / ver are optional strings. A null
 * value fails that validation ("expected string, received null"), so copied
 * nodes of this pack could no longer be pasted.
 *
 * Fix: for node types that belong to this pack only, drop null/undefined
 * values of these three keys whenever the node is serialized (which is what
 * copy, clone, save and export all go through). Valid string values are left
 * untouched, so a proper registry or git install keeps its metadata.
 */

import { app } from "../../scripts/app.js";

const PACK_METADATA_KEYS = ["cnr_id", "aux_id", "ver"];
const PATCHED = Symbol.for("mykee.packMetadataFix.patched");

// The web directory is served as /extensions/<pack folder>/..., and node
// definitions report python_module as "custom_nodes.<pack folder>". Derive
// the folder name from this file's own URL so renaming the folder still works.
function resolvePackFolder() {
    try {
        const parts = new URL(import.meta.url).pathname.split("/");
        const idx = parts.lastIndexOf("extensions");
        if (idx === -1 || idx + 1 >= parts.length - 1) return null;
        const folder = decodeURIComponent(parts[idx + 1]);
        return folder ? folder.toLowerCase() : null;
    } catch {
        return null;
    }
}

const PACK_FOLDER = resolvePackFolder();

function belongsToThisPack(nodeData) {
    if (!PACK_FOLDER) return false;
    const mod = nodeData?.python_module;
    if (typeof mod !== "string") return false;
    const parts = mod.split(".");
    if (parts.length < 2 || parts[0] !== "custom_nodes") return false;
    // The Manager also matches case-insensitively; strip a possible
    // "@version" suffix used for disabled/versioned folders.
    return parts[1].split("@")[0].toLowerCase() === PACK_FOLDER;
}

function dropNullPackMetadata(props) {
    if (!props || typeof props !== "object") return;
    for (const key of PACK_METADATA_KEYS) {
        if (Object.prototype.hasOwnProperty.call(props, key) && props[key] == null) {
            delete props[key];
        }
    }
}

app.registerExtension({
    name: "Mykee.PackMetadataFix",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!belongsToThisPack(nodeData)) return;
        const proto = nodeType?.prototype;
        if (!proto || proto[PATCHED]) return;
        const origSerialize = proto.serialize;
        if (typeof origSerialize !== "function") return;

        proto.serialize = function (...args) {
            // Clean the live node too, so the properties panel and any later
            // clone start from valid data.
            dropNullPackMetadata(this.properties);
            const data = origSerialize.apply(this, args);
            dropNullPackMetadata(data?.properties);
            return data;
        };
        proto[PATCHED] = true;
    },
});
