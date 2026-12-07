package com.atomicengine.qwen4;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.text.InputType;
import android.util.Log;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.*;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import static java.nio.charset.StandardCharsets.UTF_8;

public final class MainActivity extends Activity {
    static { System.loadLibrary("qwen4chat"); }
    private static final ExecutorService worker = Executors.newSingleThreadExecutor();
    private static final String[] models = {"IQ2_XS", "Q4_K_M-Compact"};
    private static final String[] modes = {"Auto", "CPU", "Vulkan", "Vulkan graph", "Hybrid"};
    private static final String COUNT = "Count from 1 to 30 in order, separated by commas. Output only the numbers.";
    private native String load(byte[] path, int budget, byte[] mode, int blockMs, int threads, int promptThreads);
    private native String reply(byte[] prompt, boolean compare, int limit);
    private native void cancel(boolean stop);
    private native void release();
    private Spinner model, mode;
    private EditText budget, prompt;
    private TextView status, answer;
    private Button load, send, stop;
    private LinearLayout page;
    private String loaded = "";
    private String lastAnswer = "";
    private boolean active = true;
    private volatile boolean cancelled;
    private int selectedModel;
    private boolean once;
    private int limit = 128, blockMs = 0, threads = 4, promptThreads = 4;
    private String savedBudget(int index) {
        return Integer.toString(getPreferences(MODE_PRIVATE).getInt(models[index], index == 0 ? 4096 : 6144));
    }
    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    private <T extends View> T add(T v) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-1, -2);
        p.bottomMargin = dp(8);
        page.addView(v, p);
        return v;
    }
    private TextView label(String value, int size) {
        TextView t = add(new TextView(this));
        t.setText(value);
        t.setTextSize(size);
        t.setTextColor(Color.rgb(26, 45, 53));
        return t;
    }
    private Spinner spinner(String[] values) {
        Spinner s = add(new Spinner(this));
        s.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, values));
        return s;
    }
    private Button button(String text, Runnable action) {
        Button b = add(new Button(this));
        b.setText(text);
        b.setAllCaps(false);
        b.setOnClickListener(v -> action.run());
        return b;
    }
    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        ScrollView scroll = new ScrollView(this);
        page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(22), dp(20), dp(22), dp(24));
        scroll.addView(page);
        scroll.setOnApplyWindowInsetsListener((v, insets) -> {
            android.graphics.Insets i = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
            v.setPadding(i.left, i.top, i.right, i.bottom);
            return insets;
        });
        setContentView(scroll);
        label("Qwen4 Chat", 30);
        label("35B-A3B   /   Local inference", 15);
        label("Model", 14);
        model = spinner(models);
        label("Backend   ·   Auto uses CPU", 14);
        mode = spinner(modes);
        label("Engine budget (MiB)", 14);
        budget = add(new EditText(this));
        budget.setInputType(InputType.TYPE_CLASS_NUMBER);
        budget.setText(savedBudget(0));
        model.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            public void onNothingSelected(AdapterView<?> parent) {}
            public void onItemSelected(AdapterView<?> parent, View v, int i, long id) {
                if (i != selectedModel) budget.setText(savedBudget(i));
                selectedModel = i;
            }
        });
        load = button("Load model", () -> run(false, false));
        status = label("Copy a GGUF over USB, then load the model.", 15);
        status.setTextIsSelectable(true);
        prompt = add(new EditText(this));
        prompt.setHint("Ask a question");
        prompt.setMinLines(2);
        send = button("Send", () -> run(true, false));
        stop = button("Stop", () -> { cancelled = true; cancel(true); });
        answer = label("", 19);
        answer.setTextIsSelectable(true);
        busy(false, false);
        // Only an app-private request written with adb run-as triggers measurement.
        File request = new File(getFilesDir(), "measure");
        if (request.isFile()) {
            try {
                String[] fields = new String(Files.readAllBytes(request.toPath()), UTF_8).trim().split(" +");
                Files.delete(request.toPath());
                once = fields.length > 3 && fields[3].equals("1");
                if (fields.length > 4) limit = Integer.parseInt(fields[4]);
                if (fields.length > 5) blockMs = Integer.parseInt(fields[5]);
                if (fields.length > 6) threads = Integer.parseInt(fields[6]);
                promptThreads = fields.length > 8 ? Integer.parseInt(fields[8]) : threads;
                selectedModel = Integer.parseInt(fields[0]);
                model.setSelection(selectedModel);
                mode.setSelection(Integer.parseInt(fields[1]));
                budget.setText(fields[2]);
                prompt.setText(fields.length > 7 && fields[7].equals("long") ? COUNT.replace("30", "100") : COUNT);
                run(true, true);
            } catch (Exception e) { status.setText(e.toString()); }
        }
    }
    private void busy(boolean value, boolean generating) {
        for (View v : new View[]{model, mode, budget, load, send, prompt}) v.setEnabled(!value);
        stop.setEnabled(value && generating);
        if (value) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private String memory() {
        try (java.util.stream.Stream<String> lines = Files.lines(new File("/proc/self/status").toPath())) {
            return lines.filter(s -> s.startsWith("VmHWM:") || s.startsWith("VmRSS:"))
                    .reduce("", (a, b) -> a + " " + b.trim());
        } catch (IOException e) { return "RSS unavailable"; }
    }
    public void output(byte[] data, boolean logits, String metrics) throws IOException {
        if (logits) { Files.write(new File(getFilesDir(), "logits").toPath(), data); return; }
        String text = new String(data, UTF_8);
        lastAnswer = text;
        runOnUiThread(() -> {
            if (active) {
                status.setText(metrics);
                answer.setText(text);
            }
        });
    }
    private void run(boolean generate, boolean measure) {
        String quant = models[model.getSelectedItemPosition()];
        String backend = modes[mode.getSelectedItemPosition()];
        String question = prompt.getText().toString().trim();
        if (generate && question.isEmpty()) { prompt.setError("Enter a question"); return; }
        int mib;
        try { mib = Integer.parseInt(budget.getText().toString()); }
        catch (NumberFormatException e) { budget.setError("Enter a budget in MiB"); return; }
        File weights = new File(getFilesDir(), "Qwen4-35B-A3B-AD-" + quant + ".gguf");
        String key = quant + "/" + backend + "/" + mib + (measure ? "/measure" : "");
        busy(true, generate);
        cancelled = false;
        cancel(false);
        answer.setText("");
        status.setText("Preparing " + quant + "…");
        worker.execute(() -> {
            try {
                if (!weights.isFile()) throw new IOException("Missing " + weights.getName());
                String info = "";
                if (!loaded.equals(key)) {
                    info = load(weights.getPath().getBytes(UTF_8), mib, backend.getBytes(UTF_8), measure ? blockMs : 0, measure ? threads : 4, measure ? promptThreads : 4);
                    loaded = key;
                }
                if (generate) {
                    runOnUiThread(() -> status.setText("Generating with " + key + "…"));
                    info = reply(question.getBytes(UTF_8), measure, measure ? limit : 128);
                    if (measure) {
                        if (cancelled) throw new IOException("Measurement stopped");
                        String first = info + memory() + "\nAnswer " + lastAnswer;
                        save("first", first);
                        info = "First " + first;
                        if (!once) {
                            String warm = reply(question.getBytes(UTF_8), false, limit);
                            if (cancelled) throw new IOException("Measurement stopped");
                            info += "\nRepeat " + warm + "\nAnswer " + lastAnswer;
                        }
                    }
                }
                String result = quant + " | " + info + "\n" + memory();
                if (generate && !cancelled) {
                    getPreferences(MODE_PRIVATE).edit().putInt(quant, mib).apply();
                }
                if (measure) save("result", result);
                finishRun(result);
            } catch (Exception e) {
                loaded = "";
                release();
                if (measure) save("failure", e.toString());
                finishRun(e.toString());
            }
        });
    }
    private void save(String name, String text) {
        try {
            File part = new File(getFilesDir(), name + ".tmp");
            Files.write(part.toPath(), text.getBytes(UTF_8));
            Files.move(part.toPath(), new File(getFilesDir(), name).toPath(),
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) { Log.e("Qwen4", "Cannot write measurement", e); }
    }
    private void finishRun(String text) {
        Log.i("Qwen4", text);
        runOnUiThread(() -> { if (active) { status.setText(text); busy(false, false); } });
    }
    @Override protected void onDestroy() {
        active = false;
        cancelled = true;
        cancel(true);
        worker.execute(this::release);
        super.onDestroy();
    }
}
