using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json.Nodes;

namespace BankNoteAI.Portal;

// A circuit owns its credentials. Never persist bearer tokens to browser storage.
public sealed class ApiSession : IDisposable
{
    private readonly HttpClient http;
    private string? refreshToken;
    public string? Username { get; private set; }
    public string? Role { get; private set; }
    public bool SignedIn => Username is not null;

    public ApiSession(IConfiguration config) => http = new HttpClient {
        BaseAddress = new Uri(config["ApiBaseUrl"] ?? "http://127.0.0.1:8000/") };

    private static async Task<JsonNode> Read(HttpResponseMessage response)
    {
        var text = await response.Content.ReadAsStringAsync();
        if (!response.IsSuccessStatusCode)
            throw new InvalidOperationException($"API {(int)response.StatusCode}: {text}");
        return JsonNode.Parse(text) ?? new JsonObject();
    }

    public async Task Login(string username, string password)
    {
        using var response = await http.PostAsJsonAsync("api/v1/auth/login", new { username, password });
        var json = await Read(response);
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", json["access_token"]!.GetValue<string>());
        refreshToken = json["refresh_token"]!.GetValue<string>();
        Username = json["user"]!["username"]!.GetValue<string>();
        Role = json["user"]!["role"]!.GetValue<string>();
    }

    public async Task<JsonNode> Get(string path)
    {
        using var response = await http.GetAsync(path);
        return await Read(response);
    }

    public async Task<JsonNode> Post(string path, object payload)
    {
        using var response = await http.PostAsJsonAsync(path, payload);
        return await Read(response);
    }

    public async Task<JsonNode> Analyze(string profile, Stream stream, string filename, string contentType)
    {
        using var form = new MultipartFormDataContent();
        using var content = new StreamContent(stream);
        content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        form.Add(content, "file", Path.GetFileName(filename));
        using var response = await http.PostAsync($"api/v1/decisions/analyze?profile_key={Uri.EscapeDataString(profile)}", form);
        return await Read(response);
    }

    public async Task Logout()
    {
        try { if (refreshToken is not null) using (await http.PostAsJsonAsync("api/v1/auth/logout", new { refresh_token = refreshToken })) { } }
        finally { Username = Role = refreshToken = null; http.DefaultRequestHeaders.Authorization = null; }
    }
    public void Dispose() => http.Dispose();
}
