// ComfyUI shows the text of an error only behind "See details". This shows ours at once.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const show = (detail, severity = "error") => {
    try {
        app.extensionManager.toast.add({ severity, summary: "MAGI-2 Home", detail, life: 60000 }); // for a minute, or until it is closed
    } catch (e) {
        console.warn("MAGI-2 Home:", detail, e); // a notice must never stop anything else
    }
};

app.registerExtension({
    name: "MAGI2Home.Messages",
    setup() {
        let ask = ""; // the request for a report comes just before the error it belongs to, see engine/trouble.py
        api.addEventListener("magi2home.ask", ({ detail: e }) => (ask = `\n${e.text}`));
        api.addEventListener("execution_start", () => (ask = ""));
        api.addEventListener("magi2_home_notice", ({ detail: e }) => show(e.text, "warn")); // the clip goes on: see not_tested() in engine/settings.py
        api.addEventListener("execution_error", ({ detail: e }) => {
            if (e.node_type?.startsWith("MAGI2Home") || /MAGI-?2[- ](Home|Mamad)/.test(e.exception_type)) show(e.exception_message.trim() + ask);
        });
        const queue = api.queuePrompt; // refused before the start: a missing file, no fitting card
        api.queuePrompt = async function () {
            try {
                return await queue.apply(this, arguments);
            } catch (e) {
                const found = Object.values(e.response?.node_errors ?? {}).filter((n) => n.class_type?.startsWith("MAGI2Home")).flatMap((n) => n.errors);
                const files = { LoadVideo: "a video in 'Load Video'", LoadImage: "a picture in 'Load Image'", LoadAudio: "a sound in 'Load Audio'" };
                const nodes = Object.values(arguments[1]?.output ?? {}); // the workflow: a node without a file stops ours too
                const without = Object.values(e.response?.node_errors ?? {}).filter((n) => files[n.class_type] && nodes.some((m) => m.class_type?.startsWith("MAGI2Home")));
                for (const text of new Set(without.map((n) => `Choose ${files[n.class_type]} first.`))) show(text);
                const texts = found.filter((x) => x.type === "custom_validation_failed").map((x) => x.details.replace(/^\w+ - /, ""));
                for (const text of new Set(texts)) show(text);
                throw e;
            }
        };
    },
});
