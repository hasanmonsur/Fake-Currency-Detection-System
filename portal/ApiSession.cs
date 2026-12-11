using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace BankNoteAI.Portal;

public sealed class ApiException(HttpStatusCode status, string message) : Exception(message)
{
    public HttpStatusCode Status { get; } = status;
}

// A circuit owns its credentials. Never persist bearer tokens to browser storage.
public sealed class ApiSession : IDisposable
{
    private readonly HttpClient http;
    private readonly SemaphoreSlim tokenLock = new(1, 1);
    private string? refreshToken;
    private DateTimeOffset expiresAt;
    private HashSet<string> permissions = [];
    public string? Id { get; private set; }
    public string? Username { get; private set; }
    public string? Role { get; private set; }
    public bool MustChangePassword { get; private set; }
    public bool SignedIn => Username is not null;
    public bool Can(string permission) => SignedIn && permissions.Contains(permission);

    public ApiSession(IConfiguration config) => http = new HttpClient {
        BaseAddress = new Uri(config["ApiBaseUrl"] ?? "http://127.0.0.1:8000/") };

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

    private void Tokens(JsonNode json)
    {
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", json["access_token"]!.GetValue<string>());
        refreshToken = json["refresh_token"]!.GetValue<string>();
        expiresAt = DateTimeOffset.UtcNow.AddSeconds(json["expires_in"]!.GetValue<int>());
        Identity(json["user"]!);
    }

    private async Task EnsureFresh()
    {
        if (!SignedIn || expiresAt > DateTimeOffset.UtcNow.AddSeconds(30)) return;
        await tokenLock.WaitAsync();
        try
        {
            if (expiresAt > DateTimeOffset.UtcNow.AddSeconds(30)) return;
            using var response = await http.PostAsJsonAsync("api/v1/auth/refresh", new { refresh_token = refreshToken });
            Tokens(await Read(response));
        }
        catch { Clear(); throw; }
        finally { tokenLock.Release(); }
    }

    public async Task Login(string username, string password)
    {
        using var response = await http.PostAsJsonAsync("api/v1/auth/login", new { username, password });
        Tokens(await Read(response));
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
        Tokens(await Post("api/v1/auth/password", new { current_password = currentPassword, new_password = newPassword }));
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

    public void Clear()
    {
        Id = Username = Role = refreshToken = null;
        permissions.Clear(); MustChangePassword = false;
        http.DefaultRequestHeaders.Authorization = null;
    }

    public async Task Logout()
    {
        try { if (refreshToken is not null) using (await http.PostAsJsonAsync("api/v1/auth/logout", new { refresh_token = refreshToken })) { } }
        finally { Clear(); }
    }
    public void Dispose() { http.Dispose(); tokenLock.Dispose(); }
}
