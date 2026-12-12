using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.JSInterop;

namespace BankNoteAI.Portal;

public sealed class ApiException(HttpStatusCode status, string message) : Exception(message)
{
    public HttpStatusCode Status { get; } = status;
}

// A circuit owns its access-token credentials (memory only). The rotating
// refresh token is persisted in browser storage so a page refresh restores
// the session via /auth/refresh; it is server-revocable, rotated on every
// use, and cleared on logout/expiry. Trade-off: localStorage is readable by
// page scripts, so this portal must avoid injecting untrusted HTML.
public sealed class ApiSession : IDisposable
{
    private readonly HttpClient http;
    private readonly IJSRuntime js;
    private readonly SemaphoreSlim tokenLock = new(1, 1);
    private string? refreshToken;
    private DateTimeOffset expiresAt;
    private bool restoreAttempted;
    private HashSet<string> permissions = [];
    public string? Id { get; private set; }
    public string? Username { get; private set; }
    public string? Role { get; private set; }
    public bool MustChangePassword { get; private set; }
    public bool SignedIn => Username is not null;
    public bool Can(string permission) => SignedIn && permissions.Contains(permission);

    public ApiSession(IConfiguration config, IJSRuntime js)
    {
        this.js = js;
        http = new HttpClient {
            BaseAddress = new Uri(config["ApiBaseUrl"] ?? "http://127.0.0.1:8000/") };
    }

    private static string ErrorMessage(JsonNode? json, HttpStatusCode status)
    {
        var message = json?["error"]?.ToString();
        if (string.IsNullOrWhiteSpace(message) && json?["detail"] is JsonArray errors)
            message = string.Join("; ", errors.Select(e => e?["msg"]?.ToString()));
        return message ?? json?["detail"]?.ToString() ?? $"Request failed (HTTP {(int)status}).";
    }

    private static async Task<JsonNode> Read(HttpResponseMessage response)
    {
        var text = await response.Content.ReadAsStringAsync();
        JsonNode? json = null;
        try { if (!string.IsNullOrWhiteSpace(text)) json = JsonNode.Parse(text); }
        catch (JsonException) { }
        if (!response.IsSuccessStatusCode)
            throw new ApiException(response.StatusCode, ErrorMessage(json, response.StatusCode));
        return json ?? new JsonObject();
    }

    private void Identity(JsonNode user)
    {
        Id = user["id"]?.GetValue<string>();
        Username = user["username"]!.GetValue<string>();
        Role = user["role"]!.GetValue<string>();
        MustChangePassword = user["must_change_password"]?.GetValue<bool>() ?? false;
        permissions = user["permissions"]?.AsArray().Select(p => p!.GetValue<string>()).ToHashSet() ?? [];
    }

    private async Task TokensAsync(JsonNode json)
    {
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", json["access_token"]!.GetValue<string>());
        refreshToken = json["refresh_token"]!.GetValue<string>();
        expiresAt = DateTimeOffset.UtcNow.AddSeconds(json["expires_in"]!.GetValue<int>());
        Identity(json["user"]!);
        await PersistRefreshAsync();
    }

    private async Task PersistRefreshAsync()
    {
        try { await js.InvokeVoidAsync("bankNoteAuth.save", refreshToken, Username); }
        catch { /* prerender/no-JS: persistence is best-effort */ }
    }

    private async Task ClearStoredAsync()
    {
        try { await js.InvokeVoidAsync("bankNoteAuth.clear"); }
        catch { /* best-effort */ }
    }

    /// <returns>True when a definitive answer was reached (token absent or
    /// refresh attempted); false when JS is unavailable (prerender / script
    /// not yet loaded) so a later call may retry.</returns>
    private async Task<bool> RestoreFromStorageAsync()
    {
        string? storedJson;
        try { storedJson = await js.InvokeAsync<string?>("bankNoteAuth.load"); }
        catch { return false; }
        if (string.IsNullOrWhiteSpace(storedJson)) return true;
        var storedRefresh = JsonNode.Parse(storedJson)?["refresh"]?.GetValue<string>();
        if (string.IsNullOrWhiteSpace(storedRefresh)) return true;
        try
        {
            refreshToken = storedRefresh;
            using var response = await http.PostAsJsonAsync("api/v1/auth/refresh", new { refresh_token = refreshToken });
            await TokensAsync(await Read(response));
        }
        catch
        {
            Clear();
            await ClearStoredAsync();
        }
        return true;
    }

    private async Task EnsureFresh()
    {
        if (SignedIn && expiresAt > DateTimeOffset.UtcNow.AddSeconds(30)) return;
        await tokenLock.WaitAsync();
        try
        {
            if (!SignedIn && !restoreAttempted)
            {
                restoreAttempted = await RestoreFromStorageAsync();
            }
            if (!SignedIn || expiresAt > DateTimeOffset.UtcNow.AddSeconds(30)) return;
            using var response = await http.PostAsJsonAsync("api/v1/auth/refresh", new { refresh_token = refreshToken });
            await TokensAsync(await Read(response));
        }
        catch { Clear(); await ClearStoredAsync(); throw; }
        finally { tokenLock.Release(); }
    }

    public async Task Login(string username, string password)
    {
        using var response = await http.PostAsJsonAsync("api/v1/auth/login", new { username, password });
        await TokensAsync(await Read(response));
    }

    public async Task RefreshIdentity()
    {
        try { Identity(await Get("api/v1/auth/me")); }
        catch (ApiException ex) when (ex.Status == HttpStatusCode.Unauthorized) { Clear(); throw; }
    }

    public async Task<JsonNode> Get(string path)
    {
        await EnsureFresh();
        using var response = await http.GetAsync(path);
        return await Read(response);
    }

    public async Task<string> GetText(string path)
    {
        await EnsureFresh();
        using var response = await http.GetAsync(path);
        var text = await response.Content.ReadAsStringAsync();
        if (!response.IsSuccessStatusCode)
        {
            JsonNode? json = null;
            try { if (!string.IsNullOrWhiteSpace(text)) json = JsonNode.Parse(text); }
            catch (JsonException) { }
            throw new ApiException(response.StatusCode, ErrorMessage(json, response.StatusCode));
        }
        return text;
    }

    public async Task<JsonNode> Post(string path, object payload)
    {
        await EnsureFresh();
        using var response = await http.PostAsJsonAsync(path, payload);
        return await Read(response);
    }

    public async Task<JsonNode> Patch(string path, object payload)
    {
        await EnsureFresh();
        using var response = await http.PatchAsJsonAsync(path, payload);
        return await Read(response);
    }

    public async Task<JsonNode> Delete(string path)
    {
        await EnsureFresh();
        using var response = await http.DeleteAsync(path);
        return await Read(response);
    }

    public async Task ChangePassword(string currentPassword, string newPassword)
    {
        await TokensAsync(await Post("api/v1/auth/password", new { current_password = currentPassword, new_password = newPassword }));
    }

    public async Task<JsonNode> RegisterModel(Stream manifestStream, string manifestName, Stream artifactStream, string artifactName, string signature)
    {
        await EnsureFresh();
        using var form = new MultipartFormDataContent();
        using var manifestContent = new StreamContent(manifestStream);
        manifestContent.Headers.ContentType = new MediaTypeHeaderValue("application/json");
        form.Add(manifestContent, "manifest", Path.GetFileName(manifestName));
        using var artifactContent = new StreamContent(artifactStream);
        artifactContent.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
        form.Add(artifactContent, "artifact", Path.GetFileName(artifactName));
        using var response = await http.PostAsync($"api/v1/models/register?signature={Uri.EscapeDataString(signature)}", form);
        return await Read(response);
    }

    public async Task<byte[]> GetBytes(string path)
    {
        await EnsureFresh();
        using var response = await http.GetAsync(path);
        var bytes = await response.Content.ReadAsByteArrayAsync();
        if (!response.IsSuccessStatusCode)
        {
            JsonNode? json = null;
            try { json = JsonNode.Parse(Encoding.UTF8.GetString(bytes)); }
            catch (JsonException) { }
            throw new ApiException(response.StatusCode, ErrorMessage(json, response.StatusCode));
        }
        return bytes;
    }

    public async Task<JsonNode> OcrRead(Stream stream, string filename, string contentType)
    {
        await EnsureFresh();
        using var form = new MultipartFormDataContent();
        using var content = new StreamContent(stream);
        content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        form.Add(content, "file", Path.GetFileName(filename));
        using var response = await http.PostAsync("api/v1/ocr/read", form);
        return await Read(response);
    }

    public async Task<JsonNode> CreateLearningSample(
        Stream stream, string filename, string contentType,
        string profileKey, string authenticity, string side,
        string physicalNoteId, string serial, string note)
    {
        await EnsureFresh();
        using var form = new MultipartFormDataContent();
        using var content = new StreamContent(stream);
        content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        form.Add(content, "file", Path.GetFileName(filename));
        form.Add(new StringContent(profileKey), "profile_key");
        form.Add(new StringContent(authenticity), "authenticity");
        form.Add(new StringContent(side), "side");
        form.Add(new StringContent(physicalNoteId), "physical_note_id");
        form.Add(new StringContent(serial), "serial");
        form.Add(new StringContent(note), "note");
        using var response = await http.PostAsync("api/v1/learning/samples", form);
        return await Read(response);
    }

    public async Task<JsonNode> Analyze(string profile, Stream stream, string filename, string contentType)
    {
        await EnsureFresh();
        using var form = new MultipartFormDataContent();
        using var content = new StreamContent(stream);
        content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        form.Add(content, "file", Path.GetFileName(filename));
        using var response = await http.PostAsync($"api/v1/decisions/analyze?profile_key={Uri.EscapeDataString(profile)}", form);
        return await Read(response);
    }

    public async Task<JsonNode> AnalyzeMultiview(
        string profile,
        IReadOnlyList<(byte[] Bytes, string Filename, string ContentType)> views)
    {
        await EnsureFresh();
        using var form = new MultipartFormDataContent();
        foreach (var (bytes, filename, contentType) in views)
        {
            var content = new ByteArrayContent(bytes);
            content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
            form.Add(content, "files", Path.GetFileName(filename));
        }
        using var response = await http.PostAsync(
            $"api/v1/decisions/analyze-multiview?profile_key={Uri.EscapeDataString(profile)}", form);
        return await Read(response);
    }

    public void Clear()
    {
        // Memory only: storage is wiped explicitly on logout and on definitive
        // refresh rejection — a transient 401 during startup must not destroy
        // the stored refresh token before restore gets its chance to run.
        Id = Username = Role = refreshToken = null;
        permissions.Clear(); MustChangePassword = false;
        http.DefaultRequestHeaders.Authorization = null;
    }

    /// <summary>Restore a persisted session after first render (JS ready).</summary>
    public async Task<bool> RestoreSessionAsync()
    {
        if (SignedIn) return true;
        await tokenLock.WaitAsync();
        try
        {
            if (!SignedIn && !restoreAttempted)
                restoreAttempted = await RestoreFromStorageAsync();
            return SignedIn;
        }
        finally { tokenLock.Release(); }
    }

    public async Task Logout()
    {
        try { if (refreshToken is not null) using (await http.PostAsJsonAsync("api/v1/auth/logout", new { refresh_token = refreshToken })) { } }
        finally { Clear(); await ClearStoredAsync(); }
    }
    public void Dispose() { http.Dispose(); tokenLock.Dispose(); }
}
