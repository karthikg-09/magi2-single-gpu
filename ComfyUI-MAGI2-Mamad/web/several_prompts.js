// When the number of prompts changes, ComfyUI empties the boxes and makes them tiny. This keeps what was typed, also while a box is away, and their height.
import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "MAGI2Home.SeveralPrompts",
    nodeCreated(node) {
        const number = node.comfyClass === "MAGI2HomeTextEncodeSeveral" && node.widgets?.find((w) => w.name === "prompts");
        const old = number && Object.getOwnPropertyDescriptor(number, "value");
        if (!old?.set || !old.configurable) return;
        const typed = new Map();
        const boxes = () => node.widgets.filter((w) => w.name.startsWith("prompts."));
        const spare = () => node.size[1] - node.computeSize()[1];
        let loading = false;

        const configure = node.configure;
        node.configure = function (saved) {
            loading = true; // the saved workflow has its own size
            try {
                return configure.apply(this, arguments);
            } finally {
                loading = false;
                if (saved.size) this.setSize([saved.size[0], saved.size[1]]);
            }
        };
        Object.defineProperty(number, "value", {
            configurable: true,
            enumerable: old.enumerable,
            get: old.get,
            set(count) {
                const before = boxes(), width = node.size[0], each = Math.max(60, before.length ? spare() / before.length : 0);
                for (const box of before) typed.set(box.name, box.value);
                old.set.call(this, count);
                const after = boxes();
                for (const box of after) if (typed.has(box.name)) box.value = typed.get(box.name);
                if (!loading) node.setSize([width, node.computeSize()[1] + each * after.length]);
            },
        });
    },
});
