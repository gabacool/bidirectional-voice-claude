-- Hammerspoon configuration
-- Voice input toggle for Claude Code

-- Paths
local voiceScriptsPath = "/Users/gabagool/Git/nvidia_parakeet/client/scripts"

-- State tracking
local voiceRecording = false
local menubarItem = nil
local recordingTask = nil
-- Must stay referenced: an hs.task nothing points at can be garbage-collected
-- before it exits, and then its callback (the paste) never runs. The stop task
-- lives as long as transcription takes, so long dictations lost their text.
local stopTask = nil

-- Toggle voice recording with Option+V
hs.hotkey.bind({"alt"}, "v", function()
    if voiceRecording then
        -- Stop recording
        print("Stopping voice recording...")

        -- Send stop signal. stdout is exactly the transcription; paste it.
        local stopScript = voiceScriptsPath .. "/stop_voice.sh"
        stopTask = hs.task.new("/bin/bash", function(exitCode, stdOut, stdErr)
            stopTask = nil
            local text = (stdOut or ""):gsub("^%s+", ""):gsub("%s+$", "")
            print("Voice stop finished: exit " .. tostring(exitCode) .. ", " .. #text .. " bytes")
            if text == "" then
                hs.notify.new({title="Voice Input", informativeText="No text transcribed (see /tmp/parakeet_voice.log)"}):send()
            else
                -- Paste via clipboard but preserve the user's existing clipboard
                local saved = hs.pasteboard.getContents()
                hs.pasteboard.setContents(text)
                hs.eventtap.keyStroke({"cmd"}, "v")
                hs.timer.doAfter(0.3, function()
                    if saved ~= nil then hs.pasteboard.setContents(saved) end
                end)
            end
        end, {stopScript})
        stopTask:start()

        -- Remove menubar indicator
        if menubarItem then
            menubarItem:delete()
            menubarItem = nil
        end

        voiceRecording = false
        hs.notify.new({title="Voice Input", informativeText="Transcribing & pasting..."}):send()
    else
        -- Start recording
        print("Starting voice recording...")

        -- Create menubar indicator
        menubarItem = hs.menubar.new()
        if menubarItem then
            menubarItem:setTitle("REC")
            menubarItem:setTooltip("Voice recording in progress - Option+V to stop")
        end

        -- Start recording script
        local startScript = voiceScriptsPath .. "/start_voice.sh"
        recordingTask = hs.task.new("/bin/bash", function(exitCode, stdOut, stdErr)
            print("Start script finished: " .. (stdOut or "") .. (stdErr or ""))
        end, {startScript})
        recordingTask:start()

        voiceRecording = true
        hs.notify.new({title="Voice Input", informativeText="Recording... Option+V to stop"}):send()
    end
end)

-- TTS with Option+S. Copy text (Cmd+C), then press Option+S to hear it.
--   Single press : speak (when idle) -> pause -> resume -> pause ...
--   Double press : (two quick taps within 0.4s) STOP, so the next press
--                  starts fresh on new clipboard text.
-- A single press fires immediately (no latency); a second quick press
-- overrides with a stop.
local lastSPress = 0
local function runTTSScript(name)
    hs.task.new("/bin/bash", function(exitCode, stdOut, stdErr)
        print("TTS script finished: " .. (stdOut or "") .. (stdErr or ""))
    end, {voiceScriptsPath .. "/" .. name}):start()
end

hs.hotkey.bind({"alt"}, "s", function()
    local now = hs.timer.secondsSinceEpoch()
    if now - lastSPress < 0.4 then
        -- Double tap -> stop. Reset so a 3rd press starts a fresh sequence.
        lastSPress = 0
        print("TTS double Option+S -> stop")
        runTTSScript("stop_tts.sh")
        hs.notify.new({title="TTS", informativeText="Stopped"}):send()
    else
        lastSPress = now
        print("TTS Option+S (speak/pause/resume)...")
        runTTSScript("speak_clipboard.sh")
    end
end)

-- Seek while TTS is playing. The "<" / ">" keys are Shift+comma / Shift+period,
-- so bind the comma/period keys themselves (no Shift needed to press them).
--   Option+, (Option+<) : rewind ~15s (reaches back to the start)
--   Option+. (Option+>) : fast-forward ~15s (up to what's been generated)
hs.hotkey.bind({"alt"}, ",", function()
    print("TTS Option+< -> rewind")
    runTTSScript("seek_back.sh")
end)

hs.hotkey.bind({"alt"}, ".", function()
    print("TTS Option+> -> forward")
    runTTSScript("seek_forward.sh")
end)

-- Save clipboard TTS as a WAV in ~/Downloads (same engine as Option+S).
-- ABC layout maps Option+Shift+S to Í, so hs.hotkey.bind({"alt","shift"},"s")
-- often never fires and the character is typed instead. Catch the S keycode
-- and swallow it — that is the "disable the unused Í shortcut" the combo needs.
local function saveClipboardWav()
    print("TTS Option+Shift+S -> save WAV")
    hs.task.new("/bin/bash", function(exitCode, stdOut, stdErr)
        local path = (stdOut or ""):gsub("^%s+", ""):gsub("%s+$", "")
        if exitCode == 0 and path ~= "" then
            hs.notify.new({title="TTS", informativeText="Saved " .. path}):send()
        else
            hs.notify.new({title="TTS", informativeText="Save failed"}):send()
        end
        print("TTS save finished: " .. (stdOut or "") .. (stdErr or ""))
    end, {voiceScriptsPath .. "/save_clipboard.sh"}):start()
end

local sKeyCode = hs.keycodes.map.s
saveWavTap = hs.eventtap.new({hs.eventtap.event.types.keyDown}, function(e)
    local flags = e:getFlags()
    if not (flags.alt and flags.shift) or flags.cmd or flags.ctrl then
        return false
    end
    if e:getKeyCode() ~= sKeyCode then
        return false
    end
    if e:getProperty(hs.eventtap.event.properties.keyboardEventAutorepeat) == 1 then
        return true
    end
    saveClipboardWav()
    return true
end)
saveWavTap:start()

-- Reload config with Cmd+Ctrl+R
hs.hotkey.bind({"cmd", "ctrl"}, "r", function()
    hs.reload()
end)

hs.notify.new({title="Hammerspoon", informativeText="Config loaded. Option+V=voice, Option+S=speak/pause, Option+Shift+S=save WAV, double Option+S=stop, Option+,/.=rewind/forward"}):send()
print("Hammerspoon config loaded. Option+V=voice input, Option+S=speak/pause, Option+Shift+S=save WAV, double Option+S=stop, Option+,/.=seek")
