local toast = require("@ds/toast")

local M = {}

local function preview_text(text: string): string
	if #text <= 240 then
		return text
	end
	return string.sub(text, 1, 240) .. "…"
end

function M.bind(
	value: State<string>,
	key_of: () -> string,
	context_of: () -> { project: string?, branch: string?, glossary: { string }? }
)
	local busy = ui.use_state(false)
	local undo = ui.use_state(nil :: { key: string, raw: string, applied: string }?)
	local gen = 0

	local function can_undo(): boolean
		local u = undo:get()
		if not u then
			return false
		end
		return u.key == key_of() and value:get() == u.applied
	end

	local function apply_with_undo(k: string, raw: string, out: string)
		value:set(out)
		undo:set { key = k, raw = raw, applied = out }
	end

	local function run_undo()
		local u = undo:peek()
		if not u then
			return
		end
		if u.key == key_of() and value:peek() == u.applied then
			value:set(u.raw)
		end
		undo:set(nil)
	end

	local function run(mode: "clean" | "sharpen")
		if busy:peek() then
			return
		end
		local raw = value:peek()
		if string.match(raw, "^%s*$") then
			return
		end
		local k = key_of()
		local ctx = context_of()
		gen += 1
		local mine = gen
		busy:set(true)
		ui.call("dictation.call", {
			op = "normalize",
			mode = mode,
			text = raw,
			project = ctx.project,
			branch = ctx.branch,
			glossary = ctx.glossary or {},
		}):after(function(res: any)
			if mine ~= gen then
				return
			end
			busy:set(false)
			local out = if type(res) == "table" and type(res.text) == "string" then res.text else nil
			if not out or out == "" then
				toast.show { title = ui.t("chat.normalize.failed"):get(), tone = "warning" }
				return
			end
			if mode == "sharpen" then
				toast.show {
					key = "prompt-normalize",
					tone = "info",
					duration = 16000,
					title = ui.t("chat.normalize.sharpen_title"):get(),
					body = preview_text(out),
					action = {
						label = ui.t("chat.normalize.apply"):get(),
						run = function()
							if key_of() == k then
								apply_with_undo(k, value:peek(), out)
							end
						end,
					},
				}
				return
			end
			if key_of() == k and value:peek() == raw then
				if out == raw then
					return
				end
				apply_with_undo(k, raw, out)
				toast.show {
					key = "prompt-normalize",
					tone = "success",
					duration = 8000,
					title = ui.t("chat.normalize.cleaned_title"):get(),
					body = ui.t("chat.normalize.cleaned_body"):get(),
					action = {
						label = ui.t("chat.normalize.undo"):get(),
						run = run_undo,
					},
				}
			else
				toast.show {
					key = "prompt-normalize",
					tone = "info",
					duration = 14000,
					title = ui.t("chat.normalize.ready_title"):get(),
					body = ui.t("chat.normalize.ready_body"):get(),
					action = {
						label = ui.t("chat.normalize.apply"):get(),
						run = function()
							if key_of() == k then
								apply_with_undo(k, value:peek(), out)
							end
						end,
					},
				}
			end
		end, function(err: any)
			if mine ~= gen then
				return
			end
			busy:set(false)
			local msg = if type(err) == "string" then err else nil
			toast.show { title = ui.t("chat.normalize.failed"):get(), body = msg, tone = "warning" }
		end)
	end

	return {
		clean = function()
			run("clean")
		end,
		sharpen = function()
			run("sharpen")
		end,
		busy = busy,
		can_undo = can_undo,
		undo = run_undo,
	}
end

return M
